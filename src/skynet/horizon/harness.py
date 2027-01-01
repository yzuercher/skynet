"""End-to-end Skynet Horizon Scanning Harness with delta briefings & correction logging.

Flow per scan cycle:
1. Ingest items from configured RSS/HTTP/local sources (non-GUI first).
2. Skip already-indexed URLs (optional) to avoid redundant GPU inference.
3. Triage each item with the local 7B Positivity model into a strict `<horizon_signal>`.
4. Deterministically verify evidence grounding, schema consistency, and anti-hype rules.
5. Record every step (including verifier rejections) as a TrajectoryRecord so `skynet correct`
   feeds real mistakes straight into the next Positivity token-span training round.
6. Upsert verified signals into HorizonSignalStore, render a concise Delta Briefing, and
   optionally trigger Windows-MCP `Notification` ONLY for genuinely new/upgraded `alert` items.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from skynet.correction.store import ChatMessage, TrajectoryRecord, TrajectoryStep

if TYPE_CHECKING:
    from skynet.agent.loop import ModelBackend
from skynet.horizon.evidence import verify_horizon_signal
from skynet.horizon.schemas import (
    HorizonSignal,
    extract_horizon_signals,
    strip_horizon_signals,
)
from skynet.horizon.sources import FetchedItem
from skynet.horizon.store import HorizonSignalStore, StoredSignalDelta
from skynet.mcp_bridge.client import WindowsMCPClientProtocol

HORIZON_TRIAGE_SYSTEM_PROMPT = (
    "You are Skynet Horizon Scanner, an objective, anti-hype early-warning analyst.\n"
    "Domains: ai_software, markets_economy, cybersecurity, regulation_geo.\n"
    "Rules:\n"
    "1. Output ONLY one <horizon_signal>{...}</horizon_signal> JSON block with zero surrounding text.\n"
    "2. Never use filler, flattery, or hype buzzwords (no 'revolutionär', 'bahnbrechend', 'game-changer', 'disruptiv').\n"
    "3. Ground 'evidence' verbatim in the provided <source_document> (exact facts/numbers/CVE IDs) or write 'unknown'. Never invent figures.\n"
    "4. Always state a concrete 'counter_signal' (uncertainty, limitation, or reason it may be PR/noise).\n"
    "5. Classify PR announcements, unverified rumors, or routine updates as maturity='noise', horizon='none', action='ignore'.\n"
    "6. Reserve action='alert' strictly for verified high-impact emerging_trend or accelerating events (e.g. actively exploited critical CVE, binding regulatory deadline, major market/infra shift)."
)


@dataclass(frozen=True)
class ScanCycleReport:
    """Summary of one complete Horizon Scanning Harness execution."""

    run_id: str
    items_received: int
    items_skipped_known: int
    items_triaged: int
    verified_signals: int
    rejected_outputs: int
    deltas: list[StoredSignalDelta] = field(default_factory=list)
    alerts_notified: int = 0
    briefing_markdown: str = ""
    briefing_path: str | None = None
    trajectory_path: str | None = None


def build_triage_messages(item: FetchedItem) -> list[ChatMessage]:
    """Construct minimal, deterministic prompt messages for triaging one source item."""
    doc = (
        f"<source_document>\n"
        f"source: {item.source_name}\n"
        f"default_category: {item.category}\n"
        f"published_at: {item.published_at}\n"
        f"url: {item.url}\n"
        f"title: {item.title}\n"
        f"content: {item.content}\n"
        f"</source_document>\n"
        f"Bewerte dieses Dokument für Horizon Scanning im <horizon_signal>-Format."
    )
    return [
        ChatMessage(role="system", content=HORIZON_TRIAGE_SYSTEM_PROMPT),
        ChatMessage(role="user", content=doc),
    ]


def render_delta_briefing(
    deltas: Sequence[StoredSignalDelta],
    *,
    run_id: str,
    rejected_outputs: int = 0,
    skipped_known: int = 0,
) -> str:
    """Render a crisp, zero-fluff Markdown Delta Briefing (noise & unchanged suppressed)."""
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    actionable = [
        d for d in deltas if d.status != "unchanged" and d.signal.maturity != "noise"
    ]
    noise_count = sum(1 for d in deltas if d.signal.maturity == "noise")
    unchanged_count = sum(1 for d in deltas if d.status == "unchanged")

    lines = [
        f"# Skynet Horizon Delta Briefing ({date_str})",
        f"Run: `{run_id}` | Neu/Geändert: **{len(actionable)}** | "
        f"Noise gefiltert: {noise_count} | Unverändert/Bekannt übersprungen: {unchanged_count + skipped_known} | "
        f"Verifier-Ablehnungen (für `skynet correct`): {rejected_outputs}",
        "",
    ]

    if not actionable:
        lines.append("Kein neues relevantes Signal im aktuellen Scan-Zyklus.")
        return "\n".join(lines) + "\n"

    priority_groups = (
        ("ALERT — Sofort prüfen", "alert"),
        ("DEEP DIVE — Vertiefen", "deep_dive"),
        ("WATCH — Beobachten", "watch"),
    )
    for heading, action_key in priority_groups:
        group = [d for d in actionable if d.signal.action == action_key]
        if not group:
            continue
        lines.append(f"## {heading}")
        for d in group:
            sig: HorizonSignal = d.signal
            delta_tag = (
                f"{d.previous_maturity} -> {sig.maturity}"
                if d.status in ("upgraded", "downgraded") and d.previous_maturity
                else f"NEW: {sig.maturity}"
            )
            lines.append(
                f"- **[{sig.category}] {sig.title}** (`{delta_tag}`, Horizont `{sig.horizon}`)"
            )
            lines.append(f"  - Befund: {sig.summary}")
            lines.append(f"  - Beleg: `{sig.evidence}` ({sig.source_url})")
            lines.append(f"  - Gegenpunkt/Unsicherheit: {sig.counter_signal}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


class HorizonScanningHarness:
    """Orchestrates deduplicated Horizon Scanning, grounding checks, and correction logging."""

    def __init__(
        self,
        store_path: str | Path = "data/horizon/signals.jsonl",
        trajectory_log_path: str | Path | None = "data/trajectories/horizon_runs.jsonl",
        briefing_dir: str | Path | None = "outputs/horizon",
    ) -> None:
        self.store = HorizonSignalStore(store_path)
        self.trajectory_log_path = Path(trajectory_log_path) if trajectory_log_path else None
        self.briefing_dir = Path(briefing_dir) if briefing_dir else None

    async def scan_items(
        self,
        items: Sequence[FetchedItem],
        backend: ModelBackend,
        *,
        skip_known_urls: bool = True,
        max_new_tokens: int = 320,
        notify_client: WindowsMCPClientProtocol | None = None,
    ) -> ScanCycleReport:
        """Triage fetched items, enforce grounding/anti-hype, update deltas, and log trajectories."""
        run_id = f"horizon-{uuid.uuid4().hex[:10]}"
        steps: list[TrajectoryStep] = []
        deltas: list[StoredSignalDelta] = []
        skipped_known = 0
        rejected_outputs = 0
        alerts_notified = 0

        for idx, item in enumerate(items):
            if skip_known_urls and self.store.has_url(item.url):
                skipped_known += 1
                continue

            messages = build_triage_messages(item)
            raw_output = backend.generate(messages, max_new_tokens=max_new_tokens)

            signals, parse_errors = extract_horizon_signals(raw_output)
            errors = list(parse_errors)
            leftover = strip_horizon_signals(raw_output)
            if signals and leftover:
                errors.append(f"Wrapper prose outside <horizon_signal>: {leftover[:80]!r}")

            if not signals and not errors:
                errors.append("No <horizon_signal> JSON block emitted.")

            verified_signal: HorizonSignal | None = None
            if signals and not errors:
                sig = signals[0]
                source_text = f"{item.title}\n{item.content}\n{item.url}\n{item.published_at}"
                ver = verify_horizon_signal(sig, source_text=source_text)
                if ver.valid:
                    verified_signal = sig
                else:
                    errors.extend(ver.errors)

            if verified_signal is not None:
                delta = self.store.upsert(verified_signal, persist=False)
                deltas.append(delta)
                steps.append(
                    TrajectoryStep(
                        step_index=idx,
                        prompt_messages=messages,
                        model_output=raw_output,
                        tool_name="HorizonTriage",
                        tool_arguments={"url": item.url, "category": item.category},
                        tool_result=f"{delta.status}:{verified_signal.maturity}/{verified_signal.action}",
                        tool_error=None,
                    )
                )
                if (
                    notify_client is not None
                    and delta.status in ("new", "upgraded")
                    and verified_signal.action == "alert"
                ):
                    await notify_client.call_tool(
                        "Notification",
                        {
                            "title": f"Skynet Alert [{verified_signal.category}]",
                            "message": f"{verified_signal.title}: {verified_signal.summary}"[:220],
                        },
                    )
                    alerts_notified += 1
            else:
                rejected_outputs += 1
                steps.append(
                    TrajectoryStep(
                        step_index=idx,
                        prompt_messages=messages,
                        model_output=raw_output,
                        tool_name="HorizonTriage",
                        tool_arguments={"url": item.url, "category": item.category},
                        tool_result=None,
                        tool_error="; ".join(errors),
                    )
                )

        if deltas:
            self.store.save()

        traj_path_str: str | None = None
        if self.trajectory_log_path is not None and steps:
            self.trajectory_log_path.parent.mkdir(parents=True, exist_ok=True)
            traj = TrajectoryRecord(
                run_id=run_id,
                task=f"Horizon scan ({len(items)} items)",
                model=backend.model_name,
                steps=steps,
                succeeded=rejected_outputs == 0,
            )
            with self.trajectory_log_path.open("a", encoding="utf-8") as fh:
                fh.write(traj.model_dump_json() + "\n")
            traj_path_str = str(self.trajectory_log_path)

        briefing = render_delta_briefing(
            deltas,
            run_id=run_id,
            rejected_outputs=rejected_outputs,
            skipped_known=skipped_known,
        )
        briefing_path_str: str | None = None
        if self.briefing_dir is not None:
            self.briefing_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
            bpath = self.briefing_dir / f"briefing_{stamp}_{run_id}.md"
            bpath.write_text(briefing, encoding="utf-8")
            briefing_path_str = str(bpath)

        return ScanCycleReport(
            run_id=run_id,
            items_received=len(items),
            items_skipped_known=skipped_known,
            items_triaged=len(steps),
            verified_signals=len(deltas),
            rejected_outputs=rejected_outputs,
            deltas=deltas,
            alerts_notified=alerts_notified,
            briefing_markdown=briefing,
            briefing_path=briefing_path_str,
            trajectory_path=traj_path_str,
        )
