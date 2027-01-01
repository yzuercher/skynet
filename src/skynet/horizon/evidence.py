"""Deterministic evidence grounding and anti-hype verification for Horizon Scanning.

Prevents the 3 classic LLM failure modes in Horizon Scanning:
1. Hype inflation (buzzwords like 'revolutionär', 'game-changer', 'disruptiv').
2. Hallucinated evidence (numbers, CVEs, or quotes absent from the fetched source text).
3. Confirmation bias (missing counter-signal / uncertainty on non-noise claims).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from skynet.horizon.schemas import HorizonSignal

_HYPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("de_revolutionaer", re.compile(r"(?i)\brevolution(?:är|iert|ieren)\b")),
    ("de_bahnbrechend", re.compile(r"(?i)\bbahnbrechend\w*\b")),
    ("de_gamechanger", re.compile(r"(?i)\bgame[-\s]?changer\b")),
    ("de_disruptiv", re.compile(r"(?i)\bdisruptiv\w*\b")),
    ("de_megatrend", re.compile(r"(?i)\bmegatrend\b")),
    ("de_einzigartig", re.compile(r"(?i)\b(?:beispiellos|einmalig|sensationell)\w*\b")),
    ("en_revolutionary", re.compile(r"(?i)\b(?:revolutionary|groundbreaking|unprecedented)\b")),
    ("en_paradigm_shift", re.compile(r"(?i)\bparadigm\s+shift\b")),
    ("en_massive_disruption", re.compile(r"(?i)\b(?:massive|huge|enormous)\s+(?:disruption|breakthrough)\b")),
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9äöüÄÖÜß._%+-]+")
_NUMERIC_OR_ID_RE = re.compile(
    r"(?:CVE-\d{4}-\d{4,7}|\b\d+(?:[.,]\d+)?%?|\b\d{4}\b)", re.IGNORECASE
)


@dataclass(frozen=True)
class EvidenceVerificationResult:
    """Deterministic audit result for a single HorizonSignal against raw source text."""

    valid: bool
    evidence_grounded: bool
    token_overlap: float
    hype_hits: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def detect_hype_language(text: str) -> list[str]:
    """Detect marketing/hype inflation terms in Horizon Scanning outputs."""
    if not text:
        return []
    hits: list[str] = []
    for label, pattern in _HYPE_PATTERNS:
        if pattern.search(text):
            hits.append(label)
    return hits


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def check_evidence_grounding(
    evidence: str,
    source_text: str,
    *,
    min_overlap: float = 0.55,
) -> tuple[bool, float, list[str]]:
    """Verify that *evidence* is factually supported by *source_text*.

    Checks:
    1. Exact normalized substring match (best case -> overlap 1.0).
    2. Otherwise verifies content-token overlap >= ``min_overlap`` AND that every
       concrete number / CVE ID cited in ``evidence`` appears verbatim in ``source_text``.
    """
    ev_norm = _normalize(evidence)
    src_norm = _normalize(source_text)

    if ev_norm in ("unknown", "unbekannt", "keine angabe"):
        return True, 1.0, []

    if not src_norm:
        return False, 0.0, ["Source text is empty; cannot verify evidence."]

    if ev_norm in src_norm:
        return True, 1.0, []

    errors: list[str] = []
    # Every CVE ID or numeric figure quoted in evidence must exist in the source text.
    cited_numbers = {m.group(0).lower() for m in _NUMERIC_OR_ID_RE.finditer(evidence)}
    missing_nums = sorted(num for num in cited_numbers if num not in src_norm)
    if missing_nums:
        errors.append(
            f"Unverified figure(s)/ID(s) in evidence absent from source: {', '.join(missing_nums)}."
        )

    ev_tokens = [t for t in _TOKEN_RE.findall(ev_norm) if len(t) >= 3]
    src_tokens = set(_TOKEN_RE.findall(src_norm))
    if not ev_tokens:
        return False, 0.0, ["Evidence contains no verifiable content tokens."]

    matched = sum(1 for tok in ev_tokens if tok in src_tokens)
    overlap = matched / len(ev_tokens)
    if overlap < min_overlap:
        errors.append(
            f"Evidence token overlap {overlap:.2f} below threshold {min_overlap:.2f}; "
            "cite concrete facts directly from the source."
        )

    return len(errors) == 0, overlap, errors


def verify_horizon_signal(
    signal: HorizonSignal,
    source_text: str | None = None,
    *,
    reject_hype: bool = True,
    min_evidence_overlap: float = 0.55,
) -> EvidenceVerificationResult:
    """Validate a HorizonSignal for anti-hype discipline and optional source grounding."""
    errors: list[str] = []
    warnings: list[str] = []

    hype_hits = detect_hype_language(
        f"{signal.title} {signal.summary} {signal.counter_signal}"
    )
    if reject_hype and hype_hits:
        errors.append(f"Hype/inflation language detected: {', '.join(hype_hits)}.")

    grounded = True
    overlap = 1.0
    if source_text is not None:
        grounded, overlap, ev_errors = check_evidence_grounding(
            signal.evidence,
            source_text,
            min_overlap=min_evidence_overlap,
        )
        errors.extend(ev_errors)

    if signal.maturity != "noise" and _normalize(signal.counter_signal) in (
        "none",
        "keine",
        "n/a",
        "-",
    ):
        errors.append(
            "Non-noise signals must specify a concrete uncertainty or counter_signal."
        )

    return EvidenceVerificationResult(
        valid=len(errors) == 0,
        evidence_grounded=grounded,
        token_overlap=overlap,
        hype_hits=hype_hits,
        errors=errors,
        warnings=warnings,
    )
