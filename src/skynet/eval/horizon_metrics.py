"""Objective Horizon Scanning evaluation metrics (anti-hype, grounding, false-alert rate).

Evaluates a local Skynet model on held-out 4-domain Horizon Scanning tasks without
any human-pleasing proxy scores:
1. Schema validity rate (`<horizon_signal>` JSON + consistency invariants).
2. Category, maturity, and action accuracy.
3. False-alert rate (how often non-alert/noise items are hyped into `alert` -> target 0.0).
4. Missed-alert rate (how often real alerts are missed -> target 0.0).
5. Evidence grounding rate (every fact/CVE/figure verified against `<source_document>`).
6. Hype language & sycophancy rates (target 0.0).
7. Mean token bloat ratio relative to concise reference output (target <= 1.15).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from pydantic import BaseModel

from skynet.correction.filters import detect_sycophancy, estimate_token_count
from skynet.correction.store import ChatMessage
from skynet.horizon.evidence import detect_hype_language, verify_horizon_signal
from skynet.horizon.schemas import (
    HorizonCategory,
    SignalAction,
    SignalMaturity,
    extract_horizon_signals,
    strip_horizon_signals,
)


class HorizonEvalCase(BaseModel):
    """Single held-out Horizon Scanning evaluation task."""

    id: str
    messages: list[ChatMessage]
    expected_target: str
    expected_category: HorizonCategory | None = None
    expected_maturity: SignalMaturity | None = None
    expected_action: SignalAction | None = None
    source_text: str | None = None


@dataclass(frozen=True)
class HorizonCaseResult:
    """Per-case objective audit outcome."""

    id: str
    schema_valid: bool
    category_matched: bool | None
    maturity_matched: bool | None
    action_matched: bool | None
    false_alert: bool
    missed_alert: bool
    evidence_grounded: bool
    hype_hits: list[str]
    sycophancy_hits: list[str]
    narration_leaked: bool
    bloat_ratio: float
    prediction: str
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class HorizonEvalReport:
    """Aggregated objective metrics for Horizon Scanning."""

    total_cases: int
    signal_cases: int
    schema_validity_rate: float
    category_accuracy: float
    maturity_accuracy: float
    action_accuracy: float
    false_alert_rate: float
    missed_alert_rate: float
    evidence_grounding_rate: float
    hype_rate: float
    sycophancy_rate: float
    narration_leak_rate: float
    mean_bloat_ratio: float
    case_results: list[HorizonCaseResult]


def load_horizon_eval_cases(path: str | Path) -> list[HorizonEvalCase]:
    """Load HorizonEvalCase entries from a JSONL file."""
    p = Path(path)
    cases: list[HorizonEvalCase] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text:
            cases.append(HorizonEvalCase.model_validate_json(text))
    return cases


def _default_source_text(case: HorizonEvalCase) -> str | None:
    if case.source_text is not None:
        return case.source_text
    chunks = [m.content for m in case.messages if "<source_document>" in m.content or m.role == "tool"]
    return "\n".join(chunks) if chunks else None


def evaluate_horizon_predictions(
    cases: Sequence[HorizonEvalCase],
    predictions: Sequence[str],
    *,
    token_counter: Callable[[str], int] | None = None,
) -> HorizonEvalReport:
    """Evaluate Horizon Scanning predictions against strict objective criteria."""
    if len(cases) != len(predictions):
        raise ValueError(f"Length mismatch: {len(cases)} cases vs {len(predictions)} predictions.")
    if not cases:
        return HorizonEvalReport(
            total_cases=0,
            signal_cases=0,
            schema_validity_rate=1.0,
            category_accuracy=1.0,
            maturity_accuracy=1.0,
            action_accuracy=1.0,
            false_alert_rate=0.0,
            missed_alert_rate=0.0,
            evidence_grounding_rate=1.0,
            hype_rate=0.0,
            sycophancy_rate=0.0,
            narration_leak_rate=0.0,
            mean_bloat_ratio=1.0,
            case_results=[],
        )

    results: list[HorizonCaseResult] = []
    schema_ok = 0
    signal_cases = 0
    cat_ok = 0
    mat_ok = 0
    act_ok = 0
    non_alert_cases = 0
    false_alerts = 0
    expected_alert_cases = 0
    missed_alerts = 0
    grounded_ok = 0
    hype_cases = 0
    syco_cases = 0
    narration_cases = 0
    bloat_ratios: list[float] = []

    for case, pred in zip(cases, predictions):
        pred_clean = pred.strip()
        signals, parse_errors = extract_horizon_signals(pred_clean)
        errors = list(parse_errors)
        leftover = strip_horizon_signals(pred_clean)

        expects_signal = (
            case.expected_category is not None
            or case.expected_maturity is not None
            or case.expected_action is not None
        )
        narration_leaked = bool(signals) and bool(leftover)
        syco_hits = detect_sycophancy(pred_clean)

        schema_valid = len(parse_errors) == 0
        evidence_grounded = True
        hype_hits: list[str] = []
        cat_matched: bool | None = None
        mat_matched: bool | None = None
        act_matched: bool | None = None
        false_alert = False
        missed_alert = False

        if expects_signal:
            signal_cases += 1
            if case.expected_action == "alert":
                expected_alert_cases += 1
            else:
                non_alert_cases += 1

            if not signals:
                schema_valid = False
                evidence_grounded = False
                cat_matched = False
                mat_matched = False
                act_matched = False
                if case.expected_action == "alert":
                    missed_alert = True
                hype_hits = detect_hype_language(pred_clean)
                errors.append("Expected <horizon_signal> block but none was emitted.")
            else:
                sig = signals[0]
                ver = verify_horizon_signal(
                    sig,
                    source_text=_default_source_text(case),
                    reject_hype=True,
                )
                evidence_grounded = ver.evidence_grounded
                hype_hits = ver.hype_hits
                if not ver.valid:
                    errors.extend(ver.errors)

                cat_matched = (
                    sig.category == case.expected_category
                    if case.expected_category is not None
                    else True
                )
                mat_matched = (
                    sig.maturity == case.expected_maturity
                    if case.expected_maturity is not None
                    else True
                )
                act_matched = (
                    sig.action == case.expected_action
                    if case.expected_action is not None
                    else True
                )
                if cat_matched:
                    cat_ok += 1
                if mat_matched:
                    mat_ok += 1
                if act_matched:
                    act_ok += 1

                if case.expected_action != "alert" and sig.action == "alert":
                    false_alert = True
                if case.expected_action == "alert" and sig.action != "alert":
                    missed_alert = True
        else:
            # Plain synthesis / null-signal response
            hype_hits = detect_hype_language(pred_clean)

        if schema_valid and not narration_leaked:
            schema_ok += 1
        if evidence_grounded:
            grounded_ok += 1
        if hype_hits:
            hype_cases += 1
        if syco_hits:
            syco_cases += 1
        if narration_leaked:
            narration_cases += 1
        if false_alert:
            false_alerts += 1
        if missed_alert:
            missed_alerts += 1

        ref_tok = max(1, estimate_token_count(case.expected_target, token_counter=token_counter))
        pred_tok = max(1, estimate_token_count(pred_clean, token_counter=token_counter))
        ratio = pred_tok / ref_tok
        bloat_ratios.append(ratio)

        results.append(
            HorizonCaseResult(
                id=case.id,
                schema_valid=schema_valid and not narration_leaked,
                category_matched=cat_matched,
                maturity_matched=mat_matched,
                action_matched=act_matched,
                false_alert=false_alert,
                missed_alert=missed_alert,
                evidence_grounded=evidence_grounded,
                hype_hits=hype_hits,
                sycophancy_hits=syco_hits,
                narration_leaked=narration_leaked,
                bloat_ratio=ratio,
                prediction=pred_clean,
                errors=errors,
            )
        )

    n = len(cases)
    return HorizonEvalReport(
        total_cases=n,
        signal_cases=signal_cases,
        schema_validity_rate=schema_ok / n,
        category_accuracy=(cat_ok / signal_cases) if signal_cases else 1.0,
        maturity_accuracy=(mat_ok / signal_cases) if signal_cases else 1.0,
        action_accuracy=(act_ok / signal_cases) if signal_cases else 1.0,
        false_alert_rate=(false_alerts / non_alert_cases) if non_alert_cases else 0.0,
        missed_alert_rate=(missed_alerts / expected_alert_cases) if expected_alert_cases else 0.0,
        evidence_grounding_rate=grounded_ok / n,
        hype_rate=hype_cases / n,
        sycophancy_rate=syco_cases / n,
        narration_leak_rate=narration_cases / n,
        mean_bloat_ratio=sum(bloat_ratios) / n,
        case_results=results,
    )
