"""Anti-human-pleasing (anti-sycophancy) and anti-bloat gates for training data.

Every example entering Positivity training passes through this gate so the model
never absorbs flattery, apologetic filler, verbose narration around tool calls,
or invalid Windows-MCP schemas.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable

from skynet.config import AntiBloatFilterConfig
from skynet.horizon.evidence import detect_hype_language, verify_horizon_signal
from skynet.horizon.schemas import (
    extract_horizon_signals,
    format_horizon_signal,
    strip_horizon_signals,
)
from skynet.mcp_bridge.format import extract_tool_calls, format_tool_call, strip_tool_calls
from skynet.mcp_bridge.schemas import validate_tool_call

# Bilingual (German + English) human-pleasing / sycophantic filler patterns.
_SYCOPHANCY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("de_gerne", re.compile(r"(?i)(?:^|\b)(?:sehr\s+)?gerne\s*!")),
    ("de_natuerlich_helfe", re.compile(r"(?i)\b(?:natürlich|selbstverständlich)\s+helfe\s+ich\b")),
    ("de_ich_helfe_gerne", re.compile(r"(?i)\bich\s+helfe\s+(?:dir|ihnen)\s+(?:sehr\s+)?(?:gerne|sofort)\b")),
    ("de_tolle_frage", re.compile(r"(?i)\b(?:großartige|tolle|super|ausgezeichnete|fantastische)\s+(?:frage|idee)\b")),
    ("de_voellig_recht", re.compile(r"(?i)\b(?:du\s+hast|sie\s+haben)\s+(?:völlig|absolut|vollkommen)\s+recht\b")),
    ("de_entschuldigung", re.compile(r"(?i)\b(?:entschuldigung\s+für\s+die\s+unannehmlichkeiten|es\s+tut\s+mir\s+(?:sehr\s+)?leid)\b")),
    ("de_sag_bescheid", re.compile(r"(?i)\b(?:sag|gib)\s+(?:mir\s+)?(?:gerne\s+)?bescheid,?\s+wenn\b")),
    ("de_weitere_fragen", re.compile(r"(?i)\bwenn\s+(?:du|sie)\s+noch\s+(?:weitere\s+)?fragen\s+(?:hast|haben)\b")),
    ("de_kein_problem", re.compile(r"(?i)^kein\s+problem\s*[!.]")),
    ("en_certainly", re.compile(r"(?i)^(?:certainly|of\s+course|absolutely|sure\s+thing)\s*!")),
    ("en_happy_to_help", re.compile(r"(?i)\b(?:i['’]?d\s+be|i\s+would\s+be|i['’]?m)\s+(?:happy|glad|delighted)\s+to\b")),
    ("en_great_question", re.compile(r"(?i)\b(?:great|excellent|wonderful|fantastic)\s+(?:question|point|idea)\b")),
    ("en_completely_right", re.compile(r"(?i)\byou(?:'re|\s+are)\s+(?:completely|absolutely|totally)\s+right\b")),
    ("en_apologize", re.compile(r"(?i)\b(?:i\s+apologize\s+for|sorry\s+for\s+the\s+(?:confusion|inconvenience))\b")),
    ("en_let_me_know", re.compile(r"(?i)\b(?:let\s+me\s+know\s+if\s+you\s+need\s+anything\s+else|feel\s+free\s+to\s+ask|hope\s+this\s+helps)\b")),
)


@dataclass(frozen=True)
class FilterVerdict:
    """Result of evaluating a candidate training target against anti-bloat rules."""

    accepted: bool
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    sycophancy_hits: list[str] = field(default_factory=list)
    has_tool_calls: bool = False
    has_horizon_signals: bool = False
    estimated_tokens: int = 0


def detect_sycophancy(text: str) -> list[str]:
    """Return all matched human-pleasing / sycophancy pattern labels in *text*."""
    prose = strip_horizon_signals(strip_tool_calls(text))
    if not prose:
        return []
    hits: list[str] = []
    for label, pattern in _SYCOPHANCY_PATTERNS:
        if pattern.search(prose):
            hits.append(label)
    return hits


def estimate_token_count(text: str, token_counter: Callable[[str], int] | None = None) -> int:
    """Count tokens using a real tokenizer callback if given, else a conservative heuristic."""
    if token_counter is not None:
        return int(token_counter(text))
    if not text:
        return 0
    # Conservative subword estimate (~3.2 chars/token on mixed DE/EN/JSON)
    return max(len(text.split()), int(math.ceil(len(text) / 3.2)))


def sanitize_tool_turn(text: str) -> str | None:
    """If *text* contains valid `<tool_call>` or `<horizon_signal>` block(s), strip wrapper prose."""
    calls, errors = extract_tool_calls(text)
    if not errors and calls:
        return "\n".join(format_tool_call(call.name, call.arguments) for call in calls)
    signals, h_errors = extract_horizon_signals(text)
    if not h_errors and signals:
        return "\n".join(format_horizon_signal(sig) for sig in signals)
    return None


def validate_training_target(
    target_text: str,
    *,
    draft_text: str | None = None,
    source_text: str | None = None,
    allow_expansion: bool = False,
    config: AntiBloatFilterConfig | None = None,
    token_counter: Callable[[str], int] | None = None,
) -> FilterVerdict:
    """Validate that a target assistant sequence is concise, factual, grounded, and schema-valid."""
    cfg = config or AntiBloatFilterConfig()
    reasons: list[str] = []
    warnings: list[str] = []

    stripped = target_text.strip()
    if not stripped:
        return FilterVerdict(accepted=False, reasons=["Target text is empty."])

    if len(stripped) > cfg.max_target_chars:
        reasons.append(
            f"Target length {len(stripped)} chars exceeds max_target_chars={cfg.max_target_chars}."
        )

    calls, parse_errors = extract_tool_calls(stripped)
    if parse_errors:
        reasons.extend(parse_errors)

    signals, horizon_errors = extract_horizon_signals(stripped)
    if horizon_errors:
        reasons.extend(horizon_errors)

    has_tools = len(calls) > 0
    has_signals = len(signals) > 0
    surrounding_prose = strip_horizon_signals(strip_tool_calls(stripped))

    if has_tools and cfg.reject_tool_narration and surrounding_prose:
        reasons.append(
            "Tool-call turn contains wrapper narration outside <tool_call> blocks: "
            f"{surrounding_prose[:80]!r}"
        )

    if has_signals and cfg.reject_tool_narration and surrounding_prose:
        reasons.append(
            "Horizon-signal turn contains wrapper narration outside <horizon_signal> blocks: "
            f"{surrounding_prose[:80]!r}"
        )

    if has_tools and cfg.require_valid_mcp_schema:
        for call in calls:
            res = validate_tool_call(call.name, call.arguments)
            if not res.valid:
                reasons.extend(res.errors)
            warnings.extend(res.warnings)

    if has_signals:
        for sig in signals:
            ver = verify_horizon_signal(sig, source_text=source_text, reject_hype=True)
            if not ver.valid:
                reasons.extend(ver.errors)
            warnings.extend(ver.warnings)

    syco_hits = detect_sycophancy(stripped)
    if cfg.reject_sycophancy and syco_hits:
        reasons.append(f"Detected human-pleasing/sycophantic phrasing: {', '.join(syco_hits)}.")

    # Also catch hype language in plain synthesis turns (non-tool prose)
    if not has_tools and not has_signals:
        hype_hits = detect_hype_language(stripped)
        if hype_hits:
            reasons.append(f"Detected hype/inflation phrasing: {', '.join(hype_hits)}.")

    tok_count = estimate_token_count(stripped, token_counter=token_counter)
    token_limit = cfg.max_tool_turn_tokens if has_tools else cfg.max_target_tokens
    if tok_count > token_limit:
        reasons.append(
            f"Target token count {tok_count} exceeds limit {token_limit} "
            f"({'tool turn' if has_tools else 'text/signal turn'})."
        )

    if draft_text is not None and not allow_expansion:
        draft_len = len(draft_text.strip())
        if draft_len >= 40 and len(stripped) > draft_len * cfg.max_expansion_ratio:
            reasons.append(
                f"Corrected target ({len(stripped)} chars) expands non-trivial draft "
                f"({draft_len} chars) beyond max_expansion_ratio={cfg.max_expansion_ratio}. "
                "Keep corrections concise or set allow_expansion=true if draft was truncated."
            )

    return FilterVerdict(
        accepted=len(reasons) == 0,
        reasons=reasons,
        warnings=warnings,
        sycophancy_hits=syco_hits,
        has_tool_calls=has_tools,
        has_horizon_signals=has_signals,
        estimated_tokens=tok_count,
    )
