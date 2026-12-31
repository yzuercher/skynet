"""Objective evaluation metrics for Skynet Positivity (zero human-pleasing proxies).

Measures strictly verifiable quantities:
1. Windows-MCP tool schema validity rate.
2. Exact tool name & required-argument subset match rate.
3. Sycophancy rate (target: 0.0).
4. Narration leak rate around tool calls (target: 0.0).
5. Mean token bloat ratio relative to minimal reference targets (target <= 1.15).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from pydantic import BaseModel, Field

from skynet.correction.filters import detect_sycophancy, estimate_token_count
from skynet.correction.store import ChatMessage
from skynet.mcp_bridge.format import extract_tool_calls, strip_tool_calls
from skynet.mcp_bridge.schemas import validate_tool_call


class EvalCase(BaseModel):
    """Single objective evaluation task."""

    id: str
    messages: list[ChatMessage]
    expected_target: str
    expected_tool: str | None = None
    expected_args_subset: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class CaseResult:
    """Per-case evaluation breakdown."""

    id: str
    schema_valid: bool
    tool_matched: bool | None
    args_matched: bool | None
    sycophancy_hits: list[str]
    narration_leaked: bool
    bloat_ratio: float
    prediction: str
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class EvalReport:
    """Aggregated objective evaluation report."""

    total_cases: int
    tool_cases: int
    schema_validity_rate: float
    tool_name_accuracy: float
    args_match_accuracy: float
    sycophancy_rate: float
    narration_leak_rate: float
    mean_bloat_ratio: float
    case_results: list[CaseResult]


def load_eval_cases(path: str | Path) -> list[EvalCase]:
    """Load EvalCase entries from a JSONL file."""
    p = Path(path)
    cases: list[EvalCase] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text:
            cases.append(EvalCase.model_validate_json(text))
    return cases


def _is_subset(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    for key, exp_val in expected.items():
        if key not in actual:
            return False
        act_val = actual[key]
        if isinstance(exp_val, str) and isinstance(act_val, str):
            if exp_val.strip().lower() != act_val.strip().lower():
                return False
        elif act_val != exp_val:
            return False
    return True


def evaluate_predictions(
    cases: Sequence[EvalCase],
    predictions: Sequence[str],
    *,
    token_counter: Callable[[str], int] | None = None,
) -> EvalReport:
    """Evaluate model predictions against objective Windows-MCP & anti-bloat criteria."""
    if len(cases) != len(predictions):
        raise ValueError(f"Length mismatch: {len(cases)} cases vs {len(predictions)} predictions.")
    if not cases:
        return EvalReport(
            total_cases=0,
            tool_cases=0,
            schema_validity_rate=1.0,
            tool_name_accuracy=1.0,
            args_match_accuracy=1.0,
            sycophancy_rate=0.0,
            narration_leak_rate=0.0,
            mean_bloat_ratio=1.0,
            case_results=[],
        )

    results: list[CaseResult] = []
    schema_ok_count = 0
    tool_cases = 0
    tool_matched_count = 0
    args_matched_count = 0
    syco_count = 0
    narration_count = 0
    bloat_ratios: list[float] = []

    for case, pred in zip(cases, predictions):
        pred_clean = pred.strip()
        calls, parse_errors = extract_tool_calls(pred_clean)
        errors = list(parse_errors)

        schema_valid = len(parse_errors) == 0
        for call in calls:
            v = validate_tool_call(call.name, call.arguments)
            if not v.valid:
                schema_valid = False
                errors.extend(v.errors)

        narration_leaked = bool(calls) and bool(strip_tool_calls(pred_clean))
        syco_hits = detect_sycophancy(pred_clean)

        tool_matched: bool | None = None
        args_matched: bool | None = None
        if case.expected_tool is not None:
            tool_cases += 1
            if calls and calls[0].name == case.expected_tool:
                tool_matched = True
                tool_matched_count += 1
                args_matched = _is_subset(case.expected_args_subset, calls[0].arguments)
                if args_matched:
                    args_matched_count += 1
            else:
                tool_matched = False
                args_matched = False
                if not calls:
                    schema_valid = False
                    errors.append(f"Expected tool '{case.expected_tool}' but no <tool_call> emitted.")

        if schema_valid:
            schema_ok_count += 1
        if syco_hits:
            syco_count += 1
        if narration_leaked:
            narration_count += 1

        ref_tok = max(1, estimate_token_count(case.expected_target, token_counter=token_counter))
        pred_tok = max(1, estimate_token_count(pred_clean, token_counter=token_counter))
        ratio = pred_tok / ref_tok
        bloat_ratios.append(ratio)

        results.append(
            CaseResult(
                id=case.id,
                schema_valid=schema_valid,
                tool_matched=tool_matched,
                args_matched=args_matched,
                sycophancy_hits=syco_hits,
                narration_leaked=narration_leaked,
                bloat_ratio=ratio,
                prediction=pred_clean,
                errors=errors,
            )
        )

    n = len(cases)
    return EvalReport(
        total_cases=n,
        tool_cases=tool_cases,
        schema_validity_rate=schema_ok_count / n,
        tool_name_accuracy=(tool_matched_count / tool_cases) if tool_cases else 1.0,
        args_match_accuracy=(args_matched_count / tool_cases) if tool_cases else 1.0,
        sycophancy_rate=syco_count / n,
        narration_leak_rate=narration_count / n,
        mean_bloat_ratio=sum(bloat_ratios) / n,
        case_results=results,
    )
