"""Corrective trajectory review workflow (DAgger-style positive token correction).

Turns imperfect Windows-MCP agent turns into verified, concise positive correction records:
- Never flags a turn as "negative reward" or "rejected pair".
- Replaces the draft token sequence with the minimal corrected token sequence.
- Displays the exact Positivity span diff before saving.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from skynet.config import AntiBloatFilterConfig, PositivityLossConfig
from skynet.correction.filters import (
    FilterVerdict,
    sanitize_tool_turn,
    validate_training_target,
)
from skynet.correction.store import (
    ChatMessage,
    CorrectionRecord,
    TrajectoryRecord,
    TrajectoryStep,
    append_record,
    load_trajectories,
)
from skynet.positivity.span_masking import format_span_diff_preview


@dataclass(frozen=True)
class CorrectionOutcome:
    """Result of creating a single positive correction record."""

    saved: bool
    record: CorrectionRecord | None
    verdict: FilterVerdict
    diff_preview: str


def build_correction_from_step(
    step: TrajectoryStep,
    corrected_target: str,
    *,
    source: str = "human_correction",
    allow_expansion: bool = False,
    tags: list[str] | None = None,
    notes: str | None = None,
    filter_config: AntiBloatFilterConfig | None = None,
    loss_config: PositivityLossConfig | None = None,
    output_path: str | Path | None = None,
) -> CorrectionOutcome:
    """Validate and optionally persist a corrected token sequence for a trajectory step."""
    target = corrected_target.strip()
    draft = step.model_output.strip()

    verdict = validate_training_target(
        target,
        draft_text=draft,
        allow_expansion=allow_expansion,
        config=filter_config,
    )
    preview = format_span_diff_preview(draft, target, config=loss_config)

    if not verdict.accepted:
        return CorrectionOutcome(
            saved=False,
            record=None,
            verdict=verdict,
            diff_preview=preview,
        )

    rec = CorrectionRecord(
        messages=list(step.prompt_messages),
        target=target,
        draft=draft if draft != target else None,
        source=source,  # type: ignore[arg-type]
        allow_expansion=allow_expansion,
        tags=tags or ([step.tool_name] if step.tool_name else []),
        notes=notes,
    ).ensure_id()

    if output_path is not None:
        append_record(output_path, rec)

    return CorrectionOutcome(
        saved=True,
        record=rec,
        verdict=verdict,
        diff_preview=preview,
    )


def build_correction_direct(
    messages: list[ChatMessage],
    corrected_target: str,
    *,
    draft: str | None = None,
    source: str = "human_correction",
    allow_expansion: bool = False,
    tags: list[str] | None = None,
    notes: str | None = None,
    filter_config: AntiBloatFilterConfig | None = None,
    loss_config: PositivityLossConfig | None = None,
    output_path: str | Path | None = None,
) -> CorrectionOutcome:
    """Create a validated positive/corrective training record directly from messages."""
    step = TrajectoryStep(
        step_index=0,
        prompt_messages=messages,
        model_output=draft or "",
    )
    target = corrected_target.strip()
    verdict = validate_training_target(
        target,
        draft_text=draft,
        allow_expansion=allow_expansion,
        config=filter_config,
    )
    preview = format_span_diff_preview(draft, target, config=loss_config)
    if not verdict.accepted:
        return CorrectionOutcome(saved=False, record=None, verdict=verdict, diff_preview=preview)

    rec = CorrectionRecord(
        messages=list(step.prompt_messages),
        target=target,
        draft=draft.strip() if draft and draft.strip() != target else None,
        source=source,  # type: ignore[arg-type]
        allow_expansion=allow_expansion,
        tags=tags or [],
        notes=notes,
    ).ensure_id()

    if output_path is not None:
        append_record(output_path, rec)

    return CorrectionOutcome(saved=True, record=rec, verdict=verdict, diff_preview=preview)


def run_interactive_review(
    trajectory_source: str | Path,
    output_path: str | Path,
    *,
    filter_config: AntiBloatFilterConfig | None = None,
    loss_config: PositivityLossConfig | None = None,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> int:
    """Interactive terminal workflow to correct recorded Windows-MCP trajectory steps.

    Returns the number of newly saved positive/corrective records.
    """
    trajectories: list[TrajectoryRecord] = load_trajectories(trajectory_source)
    if not trajectories:
        print_fn(f"Keine Trajektorien in {trajectory_source} gefunden.")
        return 0

    saved_count = 0
    for traj in trajectories:
        print_fn(f"\n=== Run {traj.run_id} | Aufgabe: {traj.task} ===")
        for step in traj.steps:
            if step.reviewed:
                continue

            verdict_draft = validate_training_target(step.model_output, config=filter_config)
            needs_attention = bool(step.tool_error) or not verdict_draft.accepted

            print_fn(f"\n--- Step {step.step_index} {'[FEHLER/BLOAT]' if needs_attention else '[OK]'} ---")
            if step.prompt_messages:
                last_msg = step.prompt_messages[-1]
                print_fn(f"Kontext ({last_msg.role}): {last_msg.content[:240]}")
            print_fn(f"Modell-Entwurf:\n{step.model_output}")
            if step.tool_error:
                print_fn(f"Tool-Fehler: {step.tool_error}")
            if not verdict_draft.accepted:
                print_fn(f"Anti-Bloat-Befund: {'; '.join(verdict_draft.reasons)}")

            auto_stripped = sanitize_tool_turn(step.model_output)
            if auto_stripped and auto_stripped != step.model_output.strip():
                print_fn(f"Auto-Vorschlag [a] (nur Tool-Call ohne Floskeln):\n{auto_stripped}")

            choice = input_fn(
                "Aktion: [k] Korrigieren | [a] Auto-Strip übernehmen | [p] Als Positiv übernehmen | [s] Überspringen | [q] Beenden > "
            ).strip().lower()

            if choice == "q":
                return saved_count
            if choice == "s":
                continue

            if choice == "p":
                corrected = step.model_output.strip()
            elif choice == "a" and auto_stripped:
                corrected = auto_stripped
            elif choice == "k":
                print_fn("Korrigierte Ziel-Tokenreihe eingeben (Ende mit leerer Zeile):")
                lines: list[str] = []
                while True:
                    line = input_fn("")
                    if not line:
                        break
                    lines.append(line)
                corrected = "\n".join(lines).strip()
            else:
                print_fn("Ungültige Auswahl, Schritt übersprungen.")
                continue

            outcome = build_correction_from_step(
                step,
                corrected,
                source="human_correction" if choice in ("k", "a") else "verified_trajectory",
                filter_config=filter_config,
                loss_config=loss_config,
                output_path=output_path,
            )
            print_fn(f"Positivitäts-Span-Vorschau:\n{outcome.diff_preview}")
            if outcome.saved:
                saved_count += 1
                print_fn(f"Gespeichert in {output_path} (id={outcome.record.id if outcome.record else ''}).")
            else:
                print_fn(f"Abgelehnt durch Anti-Bloat-Filter: {'; '.join(outcome.verdict.reasons)}")

    return saved_count
