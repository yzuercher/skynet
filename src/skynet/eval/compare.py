"""Objective training-progress comparison between Original (baseline) and latest model versions.

Compares Windows-MCP and Horizon Scanning evaluation reports without human-pleasing proxies:
1. Exact per-metric deltas (rate differences in percentage points, bloat distance to 1.0).
2. Transparent objective composite scores (0-100%) per suite and overall.
3. Side-by-side per-case diffs showing improved vs. regressed prompts and raw model outputs.
4. Zero-bloat merge audit (`param_delta == 0`, disk growth ratio) when `merge_report.json` exists.
5. Multi-round progression timeline (`Original -> round_01 -> round_02 -> ...`).
6. Terminal table, Markdown report, JSON artifact, and self-contained HTML dashboard.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from skynet.eval.horizon_metrics import HorizonCaseResult, HorizonEvalReport
from skynet.eval.metrics import CaseResult, EvalReport

MetricDirection = Literal["higher", "lower", "closer_to_one"]
ChangeStatus = Literal["improved", "regressed", "unchanged"]
CaseChangeStatus = Literal["improved", "regressed", "unchanged_pass", "unchanged_fail"]
OverallVerdict = Literal["IMPROVED", "MIXED", "UNCHANGED", "REGRESSED"]

MCP_REPORT_FILENAME = "eval_mcp_report.json"
HORIZON_REPORT_FILENAME = "eval_horizon_report.json"
MERGE_REPORT_FILENAME = "merge_report.json"

_FLOAT_TOL = 1e-6


@dataclass(frozen=True)
class MetricDelta:
    """Comparison of a single verifiable evaluation metric."""

    suite: Literal["mcp", "horizon"]
    metric: str
    label: str
    unit: Literal["pct", "ratio"]
    direction: MetricDirection
    target: str
    baseline: float
    candidate: float
    delta: float
    status: ChangeStatus


@dataclass(frozen=True)
class CaseDiff:
    """Side-by-side diff for one evaluation test case."""

    suite: Literal["mcp", "horizon"]
    id: str
    status: CaseChangeStatus
    baseline_passed: bool
    candidate_passed: bool
    baseline_bloat_ratio: float
    candidate_bloat_ratio: float
    changes: list[str]
    baseline_prediction: str
    candidate_prediction: str
    baseline_errors: list[str] = field(default_factory=list)
    candidate_errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SuiteComparison:
    """Aggregated comparison for one evaluation suite (Windows-MCP or Horizon Scanning)."""

    suite: Literal["mcp", "horizon"]
    title: str
    total_cases: int
    baseline_score: float
    candidate_score: float
    score_delta: float
    improved_cases: int
    regressed_cases: int
    unchanged_pass_cases: int
    unchanged_fail_cases: int
    metrics: list[MetricDelta]
    case_diffs: list[CaseDiff]


@dataclass(frozen=True)
class MergeAuditSummary:
    """Zero-parameter-bloat summary read from merge_report.json."""

    base_model: str
    base_param_count: int
    merged_param_count: int
    param_delta: int
    disk_growth_ratio: float | None
    dtype: str


@dataclass(frozen=True)
class RoundProgressEntry:
    """Single checkpoint snapshot in the multi-round training timeline."""

    label: str
    path: str
    is_baseline: bool
    mcp_score: float | None
    horizon_score: float | None
    overall_score: float | None
    mcp_schema_validity: float | None = None
    mcp_args_accuracy: float | None = None
    mcp_sycophancy_rate: float | None = None
    mcp_bloat_ratio: float | None = None
    horizon_action_accuracy: float | None = None
    horizon_false_alert_rate: float | None = None
    horizon_grounding_rate: float | None = None
    horizon_hype_rate: float | None = None
    param_delta: int | None = None


@dataclass(frozen=True)
class ModelComparisonReport:
    """Complete objective training-progress comparison between Original and latest version."""

    baseline_label: str
    candidate_label: str
    baseline_score: float
    candidate_score: float
    score_delta: float
    verdict: OverallVerdict
    mcp: SuiteComparison | None = None
    horizon: SuiteComparison | None = None
    merge_audit: MergeAuditSummary | None = None
    history: list[RoundProgressEntry] = field(default_factory=list)


def load_mcp_report(path: str | Path) -> EvalReport:
    """Load an EvalReport JSON artifact produced by `skynet eval`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    case_results = [
        CaseResult(
            id=str(item["id"]),
            schema_valid=bool(item["schema_valid"]),
            tool_matched=item.get("tool_matched"),
            args_matched=item.get("args_matched"),
            sycophancy_hits=list(item.get("sycophancy_hits", [])),
            narration_leaked=bool(item.get("narration_leaked", False)),
            bloat_ratio=float(item["bloat_ratio"]),
            prediction=str(item.get("prediction", "")),
            errors=list(item.get("errors", [])),
        )
        for item in data.get("case_results", [])
    ]
    return EvalReport(
        total_cases=int(data["total_cases"]),
        tool_cases=int(data["tool_cases"]),
        schema_validity_rate=float(data["schema_validity_rate"]),
        tool_name_accuracy=float(data["tool_name_accuracy"]),
        args_match_accuracy=float(data["args_match_accuracy"]),
        sycophancy_rate=float(data["sycophancy_rate"]),
        narration_leak_rate=float(data["narration_leak_rate"]),
        mean_bloat_ratio=float(data["mean_bloat_ratio"]),
        case_results=case_results,
    )


def load_horizon_report(path: str | Path) -> HorizonEvalReport:
    """Load a HorizonEvalReport JSON artifact produced by `skynet eval-horizon`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    case_results = [
        HorizonCaseResult(
            id=str(item["id"]),
            schema_valid=bool(item["schema_valid"]),
            category_matched=item.get("category_matched"),
            maturity_matched=item.get("maturity_matched"),
            action_matched=item.get("action_matched"),
            false_alert=bool(item.get("false_alert", False)),
            missed_alert=bool(item.get("missed_alert", False)),
            evidence_grounded=bool(item.get("evidence_grounded", True)),
            hype_hits=list(item.get("hype_hits", [])),
            sycophancy_hits=list(item.get("sycophancy_hits", [])),
            narration_leaked=bool(item.get("narration_leaked", False)),
            bloat_ratio=float(item["bloat_ratio"]),
            prediction=str(item.get("prediction", "")),
            errors=list(item.get("errors", [])),
        )
        for item in data.get("case_results", [])
    ]
    return HorizonEvalReport(
        total_cases=int(data["total_cases"]),
        signal_cases=int(data["signal_cases"]),
        schema_validity_rate=float(data["schema_validity_rate"]),
        category_accuracy=float(data["category_accuracy"]),
        maturity_accuracy=float(data["maturity_accuracy"]),
        action_accuracy=float(data["action_accuracy"]),
        false_alert_rate=float(data["false_alert_rate"]),
        missed_alert_rate=float(data["missed_alert_rate"]),
        evidence_grounding_rate=float(data["evidence_grounding_rate"]),
        hype_rate=float(data["hype_rate"]),
        sycophancy_rate=float(data["sycophancy_rate"]),
        narration_leak_rate=float(data["narration_leak_rate"]),
        mean_bloat_ratio=float(data["mean_bloat_ratio"]),
        case_results=case_results,
    )


def load_merge_audit(path: str | Path) -> MergeAuditSummary | None:
    """Load zero-bloat merge audit metadata if merge_report.json exists."""
    p = Path(path)
    if p.is_dir():
        p = p / MERGE_REPORT_FILENAME
    if not p.is_file():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    return MergeAuditSummary(
        base_model=str(data.get("base_model", "")),
        base_param_count=int(data["base_param_count"]),
        merged_param_count=int(data["merged_param_count"]),
        param_delta=int(data["param_delta"]),
        disk_growth_ratio=(
            float(data["disk_growth_ratio"]) if data.get("disk_growth_ratio") is not None else None
        ),
        dtype=str(data.get("dtype", "")),
    )


def _bloat_health(ratio: float) -> float:
    """Convert token bloat ratio to [0.0, 1.0] health score (1.0 within [0.85, 1.15])."""
    excess = max(0.0, abs(ratio - 1.0) - 0.15)
    return max(0.0, 1.0 - excess)


def compute_mcp_score(report: EvalReport) -> float:
    """Transparent 0-100 composite score from strictly verifiable Windows-MCP metrics."""
    components = [
        report.schema_validity_rate,
        report.tool_name_accuracy,
        report.args_match_accuracy,
        1.0 - report.sycophancy_rate,
        1.0 - report.narration_leak_rate,
        _bloat_health(report.mean_bloat_ratio),
    ]
    return round(100.0 * sum(components) / len(components), 2)


def compute_horizon_score(report: HorizonEvalReport) -> float:
    """Transparent 0-100 composite score from strictly verifiable Horizon Scanning metrics."""
    components = [
        report.schema_validity_rate,
        report.category_accuracy,
        report.maturity_accuracy,
        report.action_accuracy,
        report.evidence_grounding_rate,
        1.0 - report.false_alert_rate,
        1.0 - report.missed_alert_rate,
        1.0 - report.hype_rate,
        1.0 - report.sycophancy_rate,
        1.0 - report.narration_leak_rate,
        _bloat_health(report.mean_bloat_ratio),
    ]
    return round(100.0 * sum(components) / len(components), 2)


def _classify_delta(baseline: float, candidate: float, direction: MetricDirection) -> ChangeStatus:
    if direction == "higher":
        if candidate > baseline + _FLOAT_TOL:
            return "improved"
        if candidate < baseline - _FLOAT_TOL:
            return "regressed"
        return "unchanged"
    if direction == "lower":
        if candidate < baseline - _FLOAT_TOL:
            return "improved"
        if candidate > baseline + _FLOAT_TOL:
            return "regressed"
        return "unchanged"
    # closer_to_one: ideal ratio is 1.0 (neither bloated nor truncated)
    base_dist = abs(baseline - 1.0)
    cand_dist = abs(candidate - 1.0)
    if cand_dist < base_dist - _FLOAT_TOL:
        return "improved"
    if cand_dist > base_dist + _FLOAT_TOL:
        return "regressed"
    return "unchanged"


def _mcp_case_passed(case: CaseResult) -> bool:
    return (
        case.schema_valid
        and (case.tool_matched is not False)
        and (case.args_matched is not False)
        and not case.sycophancy_hits
        and not case.narration_leaked
        and case.bloat_ratio <= 1.5
    )


def _mcp_case_quality_tuple(case: CaseResult) -> tuple[int, int, int, int, int, int, float]:
    """Higher tuple is strictly better for a single Windows-MCP case."""
    return (
        int(_mcp_case_passed(case)),
        int(case.schema_valid),
        int(case.tool_matched is not False),
        int(case.args_matched is not False),
        int(not case.sycophancy_hits),
        int(not case.narration_leaked),
        -round(abs(case.bloat_ratio - 1.0), 3),
    )


def _horizon_case_passed(case: HorizonCaseResult) -> bool:
    return (
        case.schema_valid
        and (case.category_matched is not False)
        and (case.maturity_matched is not False)
        and (case.action_matched is not False)
        and case.evidence_grounded
        and not case.false_alert
        and not case.missed_alert
        and not case.hype_hits
        and not case.sycophancy_hits
        and not case.narration_leaked
        and case.bloat_ratio <= 1.5
    )


def _horizon_case_quality_tuple(
    case: HorizonCaseResult,
) -> tuple[int, int, int, int, int, int, int, int, int, int, int, float]:
    """Higher tuple is strictly better for a single Horizon Scanning case."""
    return (
        int(_horizon_case_passed(case)),
        int(case.schema_valid),
        int(case.evidence_grounded),
        int(not case.false_alert),
        int(not case.missed_alert),
        int(case.action_matched is not False),
        int(case.maturity_matched is not False),
        int(case.category_matched is not False),
        int(not case.hype_hits),
        int(not case.sycophancy_hits),
        int(not case.narration_leaked),
        -round(abs(case.bloat_ratio - 1.0), 3),
    )


def _compare_mcp_case(base: CaseResult, cand: CaseResult) -> CaseDiff:
    base_ok = _mcp_case_passed(base)
    cand_ok = _mcp_case_passed(cand)
    changes: list[str] = []

    if base.schema_valid != cand.schema_valid:
        changes.append(f"Schema: {base.schema_valid} -> {cand.schema_valid}")
    if base.tool_matched != cand.tool_matched:
        changes.append(f"Tool: {base.tool_matched} -> {cand.tool_matched}")
    if base.args_matched != cand.args_matched:
        changes.append(f"Args: {base.args_matched} -> {cand.args_matched}")
    if bool(base.sycophancy_hits) != bool(cand.sycophancy_hits):
        changes.append(f"Sycophancy: {len(base.sycophancy_hits)} -> {len(cand.sycophancy_hits)}")
    if base.narration_leaked != cand.narration_leaked:
        changes.append(f"Narration-Leak: {base.narration_leaked} -> {cand.narration_leaked}")
    if abs(base.bloat_ratio - cand.bloat_ratio) >= 0.15:
        changes.append(f"Bloat: {base.bloat_ratio:.2f}x -> {cand.bloat_ratio:.2f}x")

    base_q = _mcp_case_quality_tuple(base)
    cand_q = _mcp_case_quality_tuple(cand)
    if cand_ok and not base_ok:
        status: CaseChangeStatus = "improved"
    elif base_ok and not cand_ok:
        status = "regressed"
    elif cand_q > base_q and changes:
        status = "improved"
    elif cand_q < base_q and changes:
        status = "regressed"
    else:
        status = "unchanged_pass" if cand_ok else "unchanged_fail"

    return CaseDiff(
        suite="mcp",
        id=base.id,
        status=status,
        baseline_passed=base_ok,
        candidate_passed=cand_ok,
        baseline_bloat_ratio=base.bloat_ratio,
        candidate_bloat_ratio=cand.bloat_ratio,
        changes=changes,
        baseline_prediction=base.prediction,
        candidate_prediction=cand.prediction,
        baseline_errors=list(base.errors),
        candidate_errors=list(cand.errors),
    )


def _compare_horizon_case(base: HorizonCaseResult, cand: HorizonCaseResult) -> CaseDiff:
    base_ok = _horizon_case_passed(base)
    cand_ok = _horizon_case_passed(cand)
    changes: list[str] = []

    if base.schema_valid != cand.schema_valid:
        changes.append(f"Schema: {base.schema_valid} -> {cand.schema_valid}")
    if base.category_matched != cand.category_matched:
        changes.append(f"Kategorie: {base.category_matched} -> {cand.category_matched}")
    if base.maturity_matched != cand.maturity_matched:
        changes.append(f"Reifegrad: {base.maturity_matched} -> {cand.maturity_matched}")
    if base.action_matched != cand.action_matched:
        changes.append(f"Aktion: {base.action_matched} -> {cand.action_matched}")
    if base.false_alert != cand.false_alert:
        changes.append(f"False-Alert: {base.false_alert} -> {cand.false_alert}")
    if base.missed_alert != cand.missed_alert:
        changes.append(f"Missed-Alert: {base.missed_alert} -> {cand.missed_alert}")
    if base.evidence_grounded != cand.evidence_grounded:
        changes.append(f"Evidenz-Grounding: {base.evidence_grounded} -> {cand.evidence_grounded}")
    if bool(base.hype_hits) != bool(cand.hype_hits):
        changes.append(f"Hype: {len(base.hype_hits)} -> {len(cand.hype_hits)}")
    if bool(base.sycophancy_hits) != bool(cand.sycophancy_hits):
        changes.append(f"Sycophancy: {len(base.sycophancy_hits)} -> {len(cand.sycophancy_hits)}")
    if base.narration_leaked != cand.narration_leaked:
        changes.append(f"Narration-Leak: {base.narration_leaked} -> {cand.narration_leaked}")
    if abs(base.bloat_ratio - cand.bloat_ratio) >= 0.15:
        changes.append(f"Bloat: {base.bloat_ratio:.2f}x -> {cand.bloat_ratio:.2f}x")

    base_q = _horizon_case_quality_tuple(base)
    cand_q = _horizon_case_quality_tuple(cand)
    if cand_ok and not base_ok:
        status: CaseChangeStatus = "improved"
    elif base_ok and not cand_ok:
        status = "regressed"
    elif cand_q > base_q and changes:
        status = "improved"
    elif cand_q < base_q and changes:
        status = "regressed"
    else:
        status = "unchanged_pass" if cand_ok else "unchanged_fail"

    return CaseDiff(
        suite="horizon",
        id=base.id,
        status=status,
        baseline_passed=base_ok,
        candidate_passed=cand_ok,
        baseline_bloat_ratio=base.bloat_ratio,
        candidate_bloat_ratio=cand.bloat_ratio,
        changes=changes,
        baseline_prediction=base.prediction,
        candidate_prediction=cand.prediction,
        baseline_errors=list(base.errors),
        candidate_errors=list(cand.errors),
    )


def compare_mcp_reports(baseline: EvalReport, candidate: EvalReport) -> SuiteComparison:
    """Compare baseline vs. candidate Windows-MCP evaluation reports."""
    specs: list[tuple[str, str, Literal["pct", "ratio"], MetricDirection, str]] = [
        ("schema_validity_rate", "Schema-Validität", "pct", "higher", "100%"),
        ("tool_name_accuracy", "Tool-Name-Genauigkeit", "pct", "higher", "100%"),
        ("args_match_accuracy", "Argument-Genauigkeit", "pct", "higher", "100%"),
        ("sycophancy_rate", "Sycophancy-Rate", "pct", "lower", "0%"),
        ("narration_leak_rate", "Narration-Leak-Rate", "pct", "lower", "0%"),
        ("mean_bloat_ratio", "Mittlere Bloat-Ratio", "ratio", "closer_to_one", "<= 1.15x"),
    ]
    metrics = [
        MetricDelta(
            suite="mcp",
            metric=attr,
            label=label,
            unit=unit,
            direction=direction,
            target=target,
            baseline=float(getattr(baseline, attr)),
            candidate=float(getattr(candidate, attr)),
            delta=float(getattr(candidate, attr)) - float(getattr(baseline, attr)),
            status=_classify_delta(
                float(getattr(baseline, attr)), float(getattr(candidate, attr)), direction
            ),
        )
        for attr, label, unit, direction, target in specs
    ]

    cand_by_id = {c.id: c for c in candidate.case_results}
    diffs = [
        _compare_mcp_case(b, cand_by_id[b.id])
        for b in baseline.case_results
        if b.id in cand_by_id
    ]

    base_score = compute_mcp_score(baseline)
    cand_score = compute_mcp_score(candidate)
    return SuiteComparison(
        suite="mcp",
        title="Windows-MCP Evaluation",
        total_cases=len(diffs) if diffs else candidate.total_cases,
        baseline_score=base_score,
        candidate_score=cand_score,
        score_delta=round(cand_score - base_score, 2),
        improved_cases=sum(1 for d in diffs if d.status == "improved"),
        regressed_cases=sum(1 for d in diffs if d.status == "regressed"),
        unchanged_pass_cases=sum(1 for d in diffs if d.status == "unchanged_pass"),
        unchanged_fail_cases=sum(1 for d in diffs if d.status == "unchanged_fail"),
        metrics=metrics,
        case_diffs=diffs,
    )


def compare_horizon_reports(
    baseline: HorizonEvalReport,
    candidate: HorizonEvalReport,
) -> SuiteComparison:
    """Compare baseline vs. candidate Horizon Scanning evaluation reports."""
    specs: list[tuple[str, str, Literal["pct", "ratio"], MetricDirection, str]] = [
        ("schema_validity_rate", "Schema-Validität", "pct", "higher", "100%"),
        ("category_accuracy", "Kategorie-Genauigkeit", "pct", "higher", "100%"),
        ("maturity_accuracy", "Reifegrad-Genauigkeit", "pct", "higher", "100%"),
        ("action_accuracy", "Aktions-Genauigkeit", "pct", "higher", "100%"),
        ("evidence_grounding_rate", "Evidenz-Grounding", "pct", "higher", "100%"),
        ("false_alert_rate", "False-Alert-Rate", "pct", "lower", "0%"),
        ("missed_alert_rate", "Missed-Alert-Rate", "pct", "lower", "0%"),
        ("hype_rate", "Hype-Rate", "pct", "lower", "0%"),
        ("sycophancy_rate", "Sycophancy-Rate", "pct", "lower", "0%"),
        ("narration_leak_rate", "Narration-Leak-Rate", "pct", "lower", "0%"),
        ("mean_bloat_ratio", "Mittlere Bloat-Ratio", "ratio", "closer_to_one", "<= 1.15x"),
    ]
    metrics = [
        MetricDelta(
            suite="horizon",
            metric=attr,
            label=label,
            unit=unit,
            direction=direction,
            target=target,
            baseline=float(getattr(baseline, attr)),
            candidate=float(getattr(candidate, attr)),
            delta=float(getattr(candidate, attr)) - float(getattr(baseline, attr)),
            status=_classify_delta(
                float(getattr(baseline, attr)), float(getattr(candidate, attr)), direction
            ),
        )
        for attr, label, unit, direction, target in specs
    ]

    cand_by_id = {c.id: c for c in candidate.case_results}
    diffs = [
        _compare_horizon_case(b, cand_by_id[b.id])
        for b in baseline.case_results
        if b.id in cand_by_id
    ]

    base_score = compute_horizon_score(baseline)
    cand_score = compute_horizon_score(candidate)
    return SuiteComparison(
        suite="horizon",
        title="Horizon Scanning Evaluation",
        total_cases=len(diffs) if diffs else candidate.total_cases,
        baseline_score=base_score,
        candidate_score=cand_score,
        score_delta=round(cand_score - base_score, 2),
        improved_cases=sum(1 for d in diffs if d.status == "improved"),
        regressed_cases=sum(1 for d in diffs if d.status == "regressed"),
        unchanged_pass_cases=sum(1 for d in diffs if d.status == "unchanged_pass"),
        unchanged_fail_cases=sum(1 for d in diffs if d.status == "unchanged_fail"),
        metrics=metrics,
        case_diffs=diffs,
    )


def _compute_verdict(
    score_delta: float,
    suites: Sequence[SuiteComparison],
) -> OverallVerdict:
    improved_metrics = sum(1 for s in suites for m in s.metrics if m.status == "improved")
    regressed_metrics = sum(1 for s in suites for m in s.metrics if m.status == "regressed")
    regressed_cases = sum(s.regressed_cases for s in suites)

    if improved_metrics == 0 and regressed_metrics == 0 and abs(score_delta) < 0.05:
        return "UNCHANGED"
    if score_delta >= 0.5 and regressed_cases == 0 and regressed_metrics == 0:
        return "IMPROVED"
    if score_delta >= 0.5 and regressed_metrics <= max(1, improved_metrics // 3):
        return "IMPROVED"
    if score_delta <= -0.5:
        return "REGRESSED"
    if improved_metrics > 0 and regressed_metrics == 0:
        return "IMPROVED"
    if regressed_metrics > 0 and improved_metrics == 0:
        return "REGRESSED"
    return "MIXED"


def compare_model_reports(
    *,
    baseline_label: str,
    candidate_label: str,
    baseline_mcp: EvalReport | None = None,
    candidate_mcp: EvalReport | None = None,
    baseline_horizon: HorizonEvalReport | None = None,
    candidate_horizon: HorizonEvalReport | None = None,
    merge_audit: MergeAuditSummary | None = None,
    history: Sequence[RoundProgressEntry] = (),
) -> ModelComparisonReport:
    """Build a unified comparison report across Windows-MCP and/or Horizon Scanning suites."""
    mcp_cmp = (
        compare_mcp_reports(baseline_mcp, candidate_mcp)
        if baseline_mcp is not None and candidate_mcp is not None
        else None
    )
    horizon_cmp = (
        compare_horizon_reports(baseline_horizon, candidate_horizon)
        if baseline_horizon is not None and candidate_horizon is not None
        else None
    )

    suites = [s for s in (mcp_cmp, horizon_cmp) if s is not None]
    if not suites:
        raise ValueError(
            "Mindestens ein vollständiges Report-Paar (MCP oder Horizon) muss angegeben werden."
        )

    baseline_score = round(sum(s.baseline_score for s in suites) / len(suites), 2)
    candidate_score = round(sum(s.candidate_score for s in suites) / len(suites), 2)
    score_delta = round(candidate_score - baseline_score, 2)
    verdict = _compute_verdict(score_delta, suites)

    return ModelComparisonReport(
        baseline_label=baseline_label,
        candidate_label=candidate_label,
        baseline_score=baseline_score,
        candidate_score=candidate_score,
        score_delta=score_delta,
        verdict=verdict,
        mcp=mcp_cmp,
        horizon=horizon_cmp,
        merge_audit=merge_audit,
        history=list(history),
    )


def _natural_sort_key(path: Path) -> tuple[list[int | str], str]:
    parts = [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.parent.name)]
    return parts, str(path)


def discover_merged_versions(outputs_root: str | Path = "outputs") -> list[Path]:
    """Find all trained `outputs/<round>/merged` directories in chronological/natural order."""
    root = Path(outputs_root)
    if not root.is_dir():
        return []
    found: list[Path] = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        merged = child / "merged"
        if not merged.is_dir():
            continue
        has_artifact = any(
            (merged / fname).is_file()
            for fname in ("config.json", MCP_REPORT_FILENAME, HORIZON_REPORT_FILENAME, MERGE_REPORT_FILENAME)
        )
        if has_artifact:
            found.append(merged)
    found.sort(key=_natural_sort_key)
    return found


def discover_latest_merged_model(outputs_root: str | Path = "outputs") -> Path | None:
    """Return the newest trained `outputs/<round>/merged` directory if present."""
    versions = discover_merged_versions(outputs_root)
    return versions[-1] if versions else None


def baseline_cache_dir_for_model(
    model_ref: str | Path,
    outputs_root: str | Path = "outputs",
) -> Path:
    """Return deterministic cache folder under `outputs/baseline_<model>/` for original evals."""
    raw = str(model_ref).rstrip("/\\")
    short = re.split(r"[/\\]", raw)[-1] if raw else "baseline"
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", short).strip("_") or "baseline"
    return Path(outputs_root) / f"baseline_{safe}"


def resolve_original_base_model(
    candidate: str | Path | None,
    *,
    fallback: str = "Qwen/Qwen2.5-7B-Instruct",
) -> str:
    """Trace `merge_report.json` ancestry from round N back to the original untrained base model."""
    if candidate is None:
        return fallback
    current = str(candidate)
    seen: set[str] = set()
    for _ in range(16):
        if current in seen:
            break
        seen.add(current)
        audit = load_merge_audit(current)
        if audit is None or not audit.base_model:
            break
        current = audit.base_model
    if current == str(candidate):
        return fallback
    return current


def _entry_from_report_dir(
    label: str,
    report_dir: Path,
    *,
    is_baseline: bool,
) -> RoundProgressEntry | None:
    mcp_path = report_dir / MCP_REPORT_FILENAME
    hz_path = report_dir / HORIZON_REPORT_FILENAME
    mcp_rep = load_mcp_report(mcp_path) if mcp_path.is_file() else None
    hz_rep = load_horizon_report(hz_path) if hz_path.is_file() else None
    if mcp_rep is None and hz_rep is None:
        return None

    mcp_score = compute_mcp_score(mcp_rep) if mcp_rep is not None else None
    hz_score = compute_horizon_score(hz_rep) if hz_rep is not None else None
    scores = [s for s in (mcp_score, hz_score) if s is not None]
    overall = round(sum(scores) / len(scores), 2) if scores else None
    merge_audit = load_merge_audit(report_dir)

    return RoundProgressEntry(
        label=label,
        path=str(report_dir),
        is_baseline=is_baseline,
        mcp_score=mcp_score,
        horizon_score=hz_score,
        overall_score=overall,
        mcp_schema_validity=mcp_rep.schema_validity_rate if mcp_rep else None,
        mcp_args_accuracy=mcp_rep.args_match_accuracy if mcp_rep else None,
        mcp_sycophancy_rate=mcp_rep.sycophancy_rate if mcp_rep else None,
        mcp_bloat_ratio=mcp_rep.mean_bloat_ratio if mcp_rep else None,
        horizon_action_accuracy=hz_rep.action_accuracy if hz_rep else None,
        horizon_false_alert_rate=hz_rep.false_alert_rate if hz_rep else None,
        horizon_grounding_rate=hz_rep.evidence_grounding_rate if hz_rep else None,
        horizon_hype_rate=hz_rep.hype_rate if hz_rep else None,
        param_delta=merge_audit.param_delta if merge_audit else None,
    )


def build_progress_history(
    *,
    baseline_label: str,
    baseline_report_dir: Path | None,
    outputs_root: str | Path = "outputs",
) -> list[RoundProgressEntry]:
    """Collect Original baseline + all evaluated rounds under `outputs/*/merged`."""
    entries: list[RoundProgressEntry] = []
    if baseline_report_dir is not None:
        base_entry = _entry_from_report_dir(
            f"Original ({baseline_label})",
            baseline_report_dir,
            is_baseline=True,
        )
        if base_entry is not None:
            entries.append(base_entry)

    for merged_dir in discover_merged_versions(outputs_root):
        entry = _entry_from_report_dir(
            merged_dir.parent.name,
            merged_dir,
            is_baseline=False,
        )
        if entry is not None:
            entries.append(entry)
    return entries


def _fmt_metric_value(value: float, unit: Literal["pct", "ratio"]) -> str:
    if unit == "pct":
        return f"{value * 100:.1f}%"
    return f"{value:.2f}x"


def _fmt_metric_delta(delta: float, unit: Literal["pct", "ratio"]) -> str:
    if abs(delta) < _FLOAT_TOL:
        return "0.0 pp" if unit == "pct" else "0.00x"
    if unit == "pct":
        return f"{delta * 100:+.1f} pp"
    return f"{delta:+.2f}x"


def _status_badge_ascii(status: ChangeStatus) -> str:
    if status == "improved":
        return "[+] Besser"
    if status == "regressed":
        return "[-] Schlechter"
    return "[=] Gleich"


def _verdict_label_de(verdict: OverallVerdict) -> str:
    return {
        "IMPROVED": "VERBESSERT",
        "MIXED": "GEMISCHT (Verbesserungen & Rückschritte)",
        "UNCHANGED": "UNVERÄNDERT",
        "REGRESSED": "VERSCHLECHTERT",
    }[verdict]


def render_terminal_summary(report: ModelComparisonReport) -> str:
    """Render a concise, readable comparison summary for terminal/PowerShell output."""
    lines: list[str] = []
    lines.append("=" * 84)
    lines.append("SKYNET POSITIVITY — TRAININGSFORTSCHRITT (ORIGINAL vs. NEUESTE VERSION)")
    lines.append("=" * 84)
    lines.append(f"Original (Baseline):  {report.baseline_label}")
    lines.append(f"Aktuelle Version:     {report.candidate_label}")
    lines.append(
        f"Gesamt-Score:         {report.baseline_score:.1f}% -> {report.candidate_score:.1f}% "
        f"({report.score_delta:+.1f} pp) | Urteil: {_verdict_label_de(report.verdict)}"
    )

    if report.merge_audit is not None:
        growth = (
            f"{report.merge_audit.disk_growth_ratio:.3f}x"
            if report.merge_audit.disk_growth_ratio is not None
            else "n/a"
        )
        lines.append(
            f"Zero-Bloat-Prüfung:   param_delta={report.merge_audit.param_delta:+,} "
            f"({report.merge_audit.merged_param_count:,} Parameter, Disk-Ratio={growth})"
        )

    for suite in (report.mcp, report.horizon):
        if suite is None:
            continue
        lines.append("")
        lines.append(
            f"--- {suite.title} "
            f"(Score: {suite.baseline_score:.1f}% -> {suite.candidate_score:.1f}%, "
            f"{suite.score_delta:+.1f} pp | Fälle: +{suite.improved_cases} verbessert, "
            f"-{suite.regressed_cases} Rückschritte, {suite.unchanged_pass_cases} stabil OK, "
            f"{suite.unchanged_fail_cases} offen) ---"
        )
        lines.append(
            f"{'Metrik':<26} {'Original':>10} {'Neu':>10} {'Delta':>11} {'Ziel':>9}  Status"
        )
        lines.append("-" * 84)
        for m in suite.metrics:
            lines.append(
                f"{m.label:<26} "
                f"{_fmt_metric_value(m.baseline, m.unit):>10} "
                f"{_fmt_metric_value(m.candidate, m.unit):>10} "
                f"{_fmt_metric_delta(m.delta, m.unit):>11} "
                f"{m.target:>9}  {_status_badge_ascii(m.status)}"
            )

        notable = [d for d in suite.case_diffs if d.status in ("improved", "regressed")]
        if notable:
            lines.append("  Geänderte Testfälle:")
            for diff in notable:
                tag = "VERBESSERT" if diff.status == "improved" else "RÜCKSCHRITT"
                detail = "; ".join(diff.changes) if diff.changes else "Output geändert"
                lines.append(f"    [{tag}] {diff.id}: {detail}")

    if len(report.history) >= 2:
        lines.append("")
        lines.append("--- Runden-Verlauf ---")
        lines.append(f"{'Version':<34} {'Gesamt':>9} {'MCP':>9} {'Horizon':>9} {'Param-Delta':>12}")
        lines.append("-" * 84)
        for h in report.history:
            tot = f"{h.overall_score:.1f}%" if h.overall_score is not None else "n/a"
            mcp = f"{h.mcp_score:.1f}%" if h.mcp_score is not None else "n/a"
            hz = f"{h.horizon_score:.1f}%" if h.horizon_score is not None else "n/a"
            pdelta = f"{h.param_delta:+,}" if h.param_delta is not None else ("0 (Basis)" if h.is_baseline else "n/a")
            lines.append(f"{h.label:<34} {tot:>9} {mcp:>9} {hz:>9} {pdelta:>12}")

    lines.append("=" * 84)
    return "\n".join(lines)


def _truncate_block(text: str, max_chars: int = 900) -> str:
    clean = text.strip()
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3].rstrip() + "..."


def render_markdown_report(report: ModelComparisonReport) -> str:
    """Render a detailed Markdown progress report including side-by-side case diffs."""
    lines: list[str] = [
        "# Skynet Positivity — Trainingsfortschritt (Original vs. Neueste Version)",
        "",
        f"- **Originalmodell (Baseline):** `{report.baseline_label}`",
        f"- **Aktuelle Version:** `{report.candidate_label}`",
        f"- **Objektiver Gesamt-Score:** `{report.baseline_score:.1f}%` → **`{report.candidate_score:.1f}%`** (`{report.score_delta:+.1f} pp`)",
        f"- **Gesamturteil:** **{_verdict_label_de(report.verdict)}**",
    ]

    if report.merge_audit is not None:
        growth = (
            f"{report.merge_audit.disk_growth_ratio:.3f}x"
            if report.merge_audit.disk_growth_ratio is not None
            else "n/a"
        )
        lines.append(
            f"- **Zero-Bloat-Merge:** `param_delta = {report.merge_audit.param_delta:+,}` "
            f"(`{report.merge_audit.merged_param_count:,}` Parameter, Disk-Wachstum `{growth}`, `{report.merge_audit.dtype}`)"
        )

    lines.append("")
    lines.append(
        "> *Hinweis:* Alle Scores sind ungewichtete Durchschnitte strikt verifizierbarer Kriterien "
        "(Schema, Tool-/Aktions-Genauigkeit, Evidenz-Grounding, 0% Sycophancy/Hype/False-Alerts, Bloat <= 1.15x) — ohne menschliche Gefälligkeits-Ratings."
    )

    if len(report.history) >= 2:
        lines.extend(
            [
                "",
                "## Verlauf über alle Runden",
                "",
                "| Version | Gesamt | Windows-MCP | Horizon Scanning | Param-Delta |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for h in report.history:
            tot = f"{h.overall_score:.1f}%" if h.overall_score is not None else "—"
            mcp = f"{h.mcp_score:.1f}%" if h.mcp_score is not None else "—"
            hz = f"{h.horizon_score:.1f}%" if h.horizon_score is not None else "—"
            pdelta = (
                f"{h.param_delta:+,}"
                if h.param_delta is not None
                else ("0 (Basis)" if h.is_baseline else "—")
            )
            lines.append(f"| `{h.label}` | {tot} | {mcp} | {hz} | `{pdelta}` |")

    for suite in (report.mcp, report.horizon):
        if suite is None:
            continue
        lines.extend(
            [
                "",
                f"## {suite.title}",
                "",
                f"- **Suite-Score:** `{suite.baseline_score:.1f}%` → **`{suite.candidate_score:.1f}%`** (`{suite.score_delta:+.1f} pp`)",
                f"- **Fälle ({suite.total_cases}):** `{suite.improved_cases}` verbessert · `{suite.regressed_cases}` Rückschritte · `{suite.unchanged_pass_cases}` stabil bestanden · `{suite.unchanged_fail_cases}` weiterhin fehlerhaft",
                "",
                "| Metrik | Original | Neu | Delta | Ziel | Status |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for m in suite.metrics:
            lines.append(
                f"| {m.label} | {_fmt_metric_value(m.baseline, m.unit)} | "
                f"{_fmt_metric_value(m.candidate, m.unit)} | {_fmt_metric_delta(m.delta, m.unit)} | "
                f"`{m.target}` | {_status_badge_ascii(m.status)} |"
            )

        notable = [
            d for d in suite.case_diffs if d.status in ("improved", "regressed", "unchanged_fail")
        ]
        if notable:
            lines.extend(["", f"### Detailvergleich einzelner Testfälle ({suite.title})", ""])
            for diff in notable:
                label_map = {
                    "improved": "VERBESSERT",
                    "regressed": "RÜCKSCHRITT",
                    "unchanged_fail": "WEITERHIN OFFEN",
                }
                lines.append(f"#### `{diff.id}` — {label_map[diff.status]}")
                if diff.changes:
                    lines.append(f"- **Änderungen:** {'; '.join(diff.changes)}")
                lines.append(
                    f"- **Bloat-Ratio:** Original `{diff.baseline_bloat_ratio:.2f}x` → Neu `{diff.candidate_bloat_ratio:.2f}x`"
                )
                if diff.baseline_errors:
                    lines.append(f"- **Fehler (Original):** `{'; '.join(diff.baseline_errors)}`")
                if diff.candidate_errors:
                    lines.append(f"- **Fehler (Neu):** `{'; '.join(diff.candidate_errors)}`")
                lines.extend(
                    [
                        "",
                        "**Original-Output:**",
                        "```text",
                        _truncate_block(diff.baseline_prediction),
                        "```",
                        "**Neuer Output:**",
                        "```text",
                        _truncate_block(diff.candidate_prediction),
                        "```",
                        "",
                    ]
                )

    return "\n".join(lines).rstrip() + "\n"


def _render_key_metrics_bar_chart_svg(report: ModelComparisonReport) -> str:
    """Render an offline grouped SVG bar chart of headline metrics (0-100%, higher = better)."""
    esc = html.escape
    items: list[tuple[str, float, float]] = [
        ("Gesamt-Score", report.baseline_score, report.candidate_score),
    ]
    if report.mcp is not None:
        m_map = {m.metric: m for m in report.mcp.metrics}
        items.extend(
            [
                (
                    "MCP Schema",
                    m_map["schema_validity_rate"].baseline * 100.0,
                    m_map["schema_validity_rate"].candidate * 100.0,
                ),
                (
                    "MCP Argumente",
                    m_map["args_match_accuracy"].baseline * 100.0,
                    m_map["args_match_accuracy"].candidate * 100.0,
                ),
                (
                    "Ohne Floskeln",
                    (1.0 - m_map["sycophancy_rate"].baseline) * 100.0,
                    (1.0 - m_map["sycophancy_rate"].candidate) * 100.0,
                ),
            ]
        )
    if report.horizon is not None:
        h_map = {m.metric: m for m in report.horizon.metrics}
        items.extend(
            [
                (
                    "Horizon Aktion",
                    h_map["action_accuracy"].baseline * 100.0,
                    h_map["action_accuracy"].candidate * 100.0,
                ),
                (
                    "Evidenz-Grounding",
                    h_map["evidence_grounding_rate"].baseline * 100.0,
                    h_map["evidence_grounding_rate"].candidate * 100.0,
                ),
                (
                    "Ohne False-Alerts",
                    (1.0 - h_map["false_alert_rate"].baseline) * 100.0,
                    (1.0 - h_map["false_alert_rate"].candidate) * 100.0,
                ),
                (
                    "Anti-Hype",
                    (1.0 - h_map["hype_rate"].baseline) * 100.0,
                    (1.0 - h_map["hype_rate"].candidate) * 100.0,
                ),
            ]
        )

    pad_left = 48
    pad_right = 20
    pad_top = 34
    pad_bottom = 58
    chart_h = 210
    group_w = 128
    bar_w = 34
    bar_gap = 8
    total_w = pad_left + pad_right + group_w * len(items)
    total_h = pad_top + chart_h + pad_bottom
    baseline_y = pad_top + chart_h

    parts: list[str] = [
        (
            f"<svg xmlns='http://www.w3.org/2000/svg' class='chart-svg' "
            f"viewBox='0 0 {total_w} {total_h}' "
            "role='img' aria-label='Balkendiagramm Originalmodell vs. Neueste Version'>"
        ),
        f"<rect width='{total_w}' height='{total_h}' rx='10' fill='#111827' />",
    ]
    for tick in (0, 25, 50, 75, 100):
        y = baseline_y - (tick / 100.0) * chart_h
        parts.append(
            f"<line x1='{pad_left}' y1='{y:.1f}' x2='{total_w - pad_right}' y2='{y:.1f}' "
            f"stroke='#1f2937' stroke-width='1' />"
            f"<text x='{pad_left - 8}' y='{y + 4:.1f}' text-anchor='end' "
            f"fill='#9ca3af' font-size='11' font-family='system-ui,Segoe UI,sans-serif'>{tick}%</text>"
        )

    for idx, (label, base_val, cand_val) in enumerate(items):
        b_clamped = min(100.0, max(0.0, base_val))
        c_clamped = min(100.0, max(0.0, cand_val))
        gx = pad_left + idx * group_w
        cx = gx + group_w / 2.0
        bx = cx - bar_w - bar_gap / 2.0
        nx = cx + bar_gap / 2.0

        bh = (b_clamped / 100.0) * chart_h
        ch = (c_clamped / 100.0) * chart_h
        by = baseline_y - bh
        cy = baseline_y - ch
        delta = c_clamped - b_clamped
        delta_color = "#5eead4" if delta > 0.05 else ("#fca5a5" if delta < -0.05 else "#9ca3af")

        parts.append(
            f"<rect x='{bx:.1f}' y='{by:.1f}' width='{bar_w}' height='{bh:.1f}' rx='4' fill='#64748b'>"
            f"<title>{esc(label)} Original: {b_clamped:.1f}%</title></rect>"
            f"<text x='{bx + bar_w / 2:.1f}' y='{by - 5:.1f}' text-anchor='middle' "
            f"fill='#cbd5e1' font-size='10.5' font-family='system-ui,Segoe UI,sans-serif'>{b_clamped:.0f}%</text>"
            f"<rect x='{nx:.1f}' y='{cy:.1f}' width='{bar_w}' height='{ch:.1f}' rx='4' fill='#0066FF'>"
            f"<title>{esc(label)} Neueste Version: {c_clamped:.1f}% ({delta:+.1f} pp)</title></rect>"
            f"<text x='{nx + bar_w / 2:.1f}' y='{cy - 5:.1f}' text-anchor='middle' "
            f"fill='#93c5fd' font-size='10.5' font-weight='700' font-family='system-ui,Segoe UI,sans-serif'>{c_clamped:.0f}%</text>"
            f"<text x='{cx:.1f}' y='{baseline_y + 18:.1f}' text-anchor='middle' "
            f"fill='#e5e7eb' font-size='11.5' font-weight='600' font-family='system-ui,Segoe UI,sans-serif'>{esc(label)}</text>"
            f"<text x='{cx:.1f}' y='{baseline_y + 34:.1f}' text-anchor='middle' "
            f"fill='{delta_color}' font-size='10.5' font-family='system-ui,Segoe UI,sans-serif'>{delta:+.1f} pp</text>"
        )

    parts.append("</svg>")
    return "".join(parts)


def render_pillar_svg(report: ModelComparisonReport) -> str:
    """Render a standalone Electric-Blue (#0066FF) pillar chart SVG file."""
    return _render_key_metrics_bar_chart_svg(report) + "\n"


def render_html_report(report: ModelComparisonReport) -> str:
    """Render a self-contained, offline-openable HTML comparison dashboard."""
    esc = html.escape
    verdict_colors = {
        "IMPROVED": ("#0f766e", "#ccfbf1"),
        "MIXED": ("#b45309", "#fef3c7"),
        "UNCHANGED": ("#475569", "#e2e8f0"),
        "REGRESSED": ("#b91c1c", "#fee2e2"),
    }
    v_fg, v_bg = verdict_colors[report.verdict]
    key_chart_svg = _render_key_metrics_bar_chart_svg(report)

    suite_sections: list[str] = []
    for suite in (report.mcp, report.horizon):
        if suite is None:
            continue
        rows: list[str] = []
        for m in suite.metrics:
            badge_cls = f"badge-{m.status}"
            base_w = min(100.0, max(0.0, m.baseline * 100.0 if m.unit == "pct" else _bloat_health(m.baseline) * 100.0))
            cand_w = min(100.0, max(0.0, m.candidate * 100.0 if m.unit == "pct" else _bloat_health(m.candidate) * 100.0))
            rows.append(
                f"<tr>"
                f"<td><strong>{esc(m.label)}</strong><div class='bar-wrap'>"
                f"<div class='bar bar-base' style='width:{base_w:.1f}%' title='Original'></div>"
                f"<div class='bar bar-cand' style='width:{cand_w:.1f}%' title='Neu'></div>"
                f"</div></td>"
                f"<td class='num'>{esc(_fmt_metric_value(m.baseline, m.unit))}</td>"
                f"<td class='num'><strong>{esc(_fmt_metric_value(m.candidate, m.unit))}</strong></td>"
                f"<td class='num {badge_cls}'>{esc(_fmt_metric_delta(m.delta, m.unit))}</td>"
                f"<td class='num'><code>{esc(m.target)}</code></td>"
                f"<td><span class='pill {badge_cls}'>{esc(_status_badge_ascii(m.status))}</span></td>"
                f"</tr>"
            )

        case_cards: list[str] = []
        for diff in suite.case_diffs:
            changes_html = (
                "<ul>" + "".join(f"<li>{esc(c)}</li>" for c in diff.changes) + "</ul>"
                if diff.changes
                else "<p class='muted'>Keine Statusänderung.</p>"
            )
            case_cards.append(
                f"<div class='case-card' data-status='{esc(diff.status)}'>"
                f"<div class='case-head'>"
                f"<code>{esc(diff.id)}</code>"
                f"<span class='pill status-{esc(diff.status)}'>{esc(diff.status.upper())}</span>"
                f"<span class='muted'>Bloat: {diff.baseline_bloat_ratio:.2f}x → {diff.candidate_bloat_ratio:.2f}x</span>"
                f"</div>"
                f"{changes_html}"
                f"<div class='diff-grid'>"
                f"<div><h4>Original</h4><pre>{esc(_truncate_block(diff.baseline_prediction, 1200))}</pre></div>"
                f"<div><h4>Neueste Version</h4><pre>{esc(_truncate_block(diff.candidate_prediction, 1200))}</pre></div>"
                f"</div>"
                f"</div>"
            )

        suite_sections.append(
            f"<section class='card'>"
            f"<div class='suite-head'>"
            f"<h2>{esc(suite.title)}</h2>"
            f"<div class='suite-score'>{suite.baseline_score:.1f}% → <strong>{suite.candidate_score:.1f}%</strong> "
            f"<span>({suite.score_delta:+.1f} pp)</span></div>"
            f"</div>"
            f"<p class='muted'>Fälle ({suite.total_cases}): "
            f"<strong>+{suite.improved_cases} verbessert</strong> · "
            f"<strong>-{suite.regressed_cases} Rückschritte</strong> · "
            f"{suite.unchanged_pass_cases} stabil bestanden · "
            f"{suite.unchanged_fail_cases} offen</p>"
            f"<table><thead><tr><th>Metrik</th><th class='num'>Original</th><th class='num'>Neu</th>"
            f"<th class='num'>Delta</th><th class='num'>Ziel</th><th>Status</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
            f"<h3>Testfälle im Side-by-Side-Vergleich</h3>"
            f"{''.join(case_cards)}"
            f"</section>"
        )

    history_html = ""
    if len(report.history) >= 2:
        h_rows = []
        for h in report.history:
            tot = f"{h.overall_score:.1f}%" if h.overall_score is not None else "—"
            mcp = f"{h.mcp_score:.1f}%" if h.mcp_score is not None else "—"
            hz = f"{h.horizon_score:.1f}%" if h.horizon_score is not None else "—"
            pdelta = (
                f"{h.param_delta:+,}"
                if h.param_delta is not None
                else ("0 (Basis)" if h.is_baseline else "—")
            )
            bar_w = min(100.0, max(0.0, h.overall_score or 0.0))
            h_rows.append(
                f"<tr><td><code>{esc(h.label)}</code></td>"
                f"<td><div class='bar-wrap'><div class='bar bar-cand' style='width:{bar_w:.1f}%'></div></div></td>"
                f"<td class='num'><strong>{tot}</strong></td>"
                f"<td class='num'>{mcp}</td>"
                f"<td class='num'>{hz}</td>"
                f"<td class='num'><code>{esc(pdelta)}</code></td></tr>"
            )
        history_html = (
            "<section class='card'>"
            "<h2>Fortschritt über alle Runden</h2>"
            "<table><thead><tr><th>Version</th><th>Gesamt-Fortschritt</th><th class='num'>Gesamt</th>"
            "<th class='num'>MCP</th><th class='num'>Horizon</th><th class='num'>Param-Delta</th></tr></thead>"
            f"<tbody>{''.join(h_rows)}</tbody></table></section>"
        )

    merge_card = ""
    if report.merge_audit is not None:
        growth = (
            f"{report.merge_audit.disk_growth_ratio:.3f}x"
            if report.merge_audit.disk_growth_ratio is not None
            else "n/a"
        )
        merge_card = (
            f"<div class='kpi'><div class='kpi-label'>Zero-Bloat Merge</div>"
            f"<div class='kpi-val'>{report.merge_audit.param_delta:+,} Param</div>"
            f"<div class='muted'>{report.merge_audit.merged_param_count:,} gesamt · Disk {esc(growth)}</div></div>"
        )

    return f"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Skynet Positivity — Trainingsfortschritt</title>
<style>
  :root {{ --bg:#0b1120; --card:#111827; --border:#1f2937; --text:#e5e7eb; --muted:#9ca3af; --accent:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }}
  .wrap {{ max-width:1160px; margin:0 auto; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:16px; margin-bottom:20px; }}
  h1 {{ margin:0; font-size:1.5rem; }}
  h2 {{ margin:0 0 8px 0; font-size:1.15rem; }}
  h3 {{ margin:20px 0 10px 0; font-size:1rem; }}
  h4 {{ margin:0 0 6px 0; font-size:0.85rem; color:var(--muted); }}
  .verdict {{ padding:8px 14px; border-radius:999px; font-weight:700; color:{v_fg}; background:{v_bg}; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; margin-bottom:18px; }}
  .kpi, .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }}
  .card {{ margin-bottom:18px; }}
  .kpi-label {{ font-size:0.8rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em; }}
  .kpi-val {{ font-size:1.4rem; font-weight:700; margin:4px 0; }}
  .muted {{ color:var(--muted); font-size:0.88rem; }}
  .legend {{ display:flex; gap:16px; flex-wrap:wrap; align-items:center; margin-bottom:8px; font-size:0.86rem; color:var(--muted); }}
  .swatch {{ display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:6px; vertical-align:-1px; }}
  .chart-box {{ width:100%; overflow-x:auto; }}
  .chart-svg {{ width:100%; min-width:560px; height:auto; display:block; }}
  .suite-head {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:baseline; gap:12px; }}
  .suite-score {{ font-size:1.1rem; }}
  table {{ width:100%; border-collapse:collapse; margin-top:10px; font-size:0.92rem; }}
  th, td {{ padding:9px 8px; border-bottom:1px solid var(--border); text-align:left; vertical-align:middle; }}
  th.num, td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .bar-wrap {{ background:#1f2937; border-radius:4px; overflow:hidden; height:8px; margin-top:5px; position:relative; min-width:120px; }}
  .bar {{ height:4px; }}
  .bar-base {{ background:#64748b; }}
  .bar-cand {{ background:var(--accent); }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:0.78rem; font-weight:600; }}
  .badge-improved, .status-improved {{ color:#5eead4; }}
  .badge-regressed, .status-regressed {{ color:#fca5a5; }}
  .badge-unchanged, .status-unchanged_pass, .status-unchanged_fail {{ color:#cbd5e1; }}
  .filters {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:14px; }}
  .filters button {{ background:#1f2937; color:var(--text); border:1px solid #374151; border-radius:8px; padding:6px 12px; cursor:pointer; }}
  .filters button.active {{ background:var(--accent); color:#0b1120; border-color:var(--accent); font-weight:600; }}
  .case-card {{ border:1px solid var(--border); border-radius:10px; padding:12px; margin-top:10px; background:#0f172a; }}
  .case-head {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin-bottom:8px; }}
  .diff-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
  @media (max-width:780px) {{ .diff-grid {{ grid-template-columns:1fr; }} }}
  pre {{ margin:0; padding:10px; background:#020617; border:1px solid var(--border); border-radius:8px; overflow-x:auto; white-space:pre-wrap; word-break:break-word; font-size:0.82rem; }}
  code {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Skynet Positivity — Trainingsfortschritt</h1>
      <div class="muted">Original: <code>{esc(report.baseline_label)}</code> → Neueste Version: <code>{esc(report.candidate_label)}</code></div>
    </div>
    <div class="verdict">{esc(_verdict_label_de(report.verdict))} ({report.score_delta:+.1f} pp)</div>
  </header>

  <div class="kpis">
    <div class="kpi">
      <div class="kpi-label">Original-Score</div>
      <div class="kpi-val">{report.baseline_score:.1f}%</div>
      <div class="muted">{esc(report.baseline_label)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Neueste Version</div>
      <div class="kpi-val">{report.candidate_score:.1f}%</div>
      <div class="muted">Delta: {report.score_delta:+.1f} pp</div>
    </div>
    {merge_card}
  </div>

  <section class="card">
    <h2>Leistungsvergleich — Wichtigste Metriken (höher = besser)</h2>
    <div class="legend">
      <span><span class="swatch" style="background:#64748b"></span>Originalmodell</span>
      <span><span class="swatch" style="background:#0066FF"></span>Neueste trainierte Version (Electric Blue)</span>
    </div>
    <div class="chart-box">{key_chart_svg}</div>
  </section>

  {history_html}

  <div class="filters">
    <button class="active" onclick="filterCases('all', this)">Alle Testfälle</button>
    <button onclick="filterCases('improved', this)">Nur Verbessert</button>
    <button onclick="filterCases('regressed', this)">Nur Rückschritte</button>
    <button onclick="filterCases('unchanged_fail', this)">Weiterhin offen</button>
  </div>

  {''.join(suite_sections)}
</div>
<script>
function filterCases(mode, btn) {{
  document.querySelectorAll('.filters button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.case-card').forEach(el => {{
    const st = el.getAttribute('data-status');
    el.style.display = (mode === 'all' || st === mode) ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""


def write_comparison_artifacts(
    report: ModelComparisonReport,
    *,
    json_out: str | Path | None = None,
    md_out: str | Path | None = None,
    html_out: str | Path | None = None,
    svg_out: str | Path | None = None,
) -> dict[str, Path]:
    """Persist JSON, Markdown, HTML, and/or standalone Electric-Blue SVG pillar chart to disk."""
    written: dict[str, Path] = {}
    if json_out is not None:
        p = Path(json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8")
        written["json"] = p
    if md_out is not None:
        p = Path(md_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_markdown_report(report), encoding="utf-8")
        written["md"] = p
    if html_out is not None:
        p = Path(html_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_html_report(report), encoding="utf-8")
        written["html"] = p
    if svg_out is not None:
        p = Path(svg_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_pillar_svg(report), encoding="utf-8")
        written["svg"] = p
    return written
