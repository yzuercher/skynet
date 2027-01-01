"""Strict, compact Horizon Scanning signal schema and `<horizon_signal>` serialization.

Covers the 4 core domains:
- ai_software: KI, Software & Automatisierung
- markets_economy: Wirtschaft, Märkte & Finanzen
- cybersecurity: Cybersecurity & IT-Infrastruktur
- regulation_geo: Regulierung, Recht & Geopolitik (inkl. CH/EU)
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Literal

from pydantic import BaseModel, Field, model_validator

HorizonCategory = Literal[
    "ai_software",
    "markets_economy",
    "cybersecurity",
    "regulation_geo",
]
SignalMaturity = Literal["noise", "weak_signal", "emerging_trend", "accelerating"]
ImpactHorizon = Literal["0-6m", "6-24m", "2-5y", "none"]
SignalAction = Literal["ignore", "watch", "deep_dive", "alert"]

HORIZON_SIGNAL_OPEN = "<horizon_signal>"
HORIZON_SIGNAL_CLOSE = "</horizon_signal>"
_HORIZON_SIGNAL_RE = re.compile(
    r"<horizon_signal>\s*(\{.*?\})\s*</horizon_signal>", re.DOTALL
)

MATURITY_RANK: dict[str, int] = {
    "noise": 0,
    "weak_signal": 1,
    "emerging_trend": 2,
    "accelerating": 3,
}


class HorizonSignal(BaseModel):
    """Compact, verifiable Horizon Scanning assessment for a single observed item."""

    title: str = Field(min_length=4, max_length=140)
    category: HorizonCategory
    maturity: SignalMaturity
    horizon: ImpactHorizon
    action: SignalAction
    evidence: str = Field(
        min_length=4,
        max_length=320,
        description="Verbatim factual excerpt or 'unknown' grounded directly in the source.",
    )
    counter_signal: str = Field(
        min_length=4,
        max_length=240,
        description="Primary uncertainty, limitation, or reason the signal may be noise/overstated.",
    )
    summary: str = Field(
        min_length=8,
        max_length=260,
        description="Factual 1-2 sentence assessment without hype or filler.",
    )
    source_url: str = Field(default="unknown", max_length=500)

    @model_validator(mode="after")
    def _enforce_consistency(self) -> "HorizonSignal":
        if self.maturity == "noise":
            if self.action != "ignore":
                raise ValueError("Signals with maturity='noise' must use action='ignore'.")
            if self.horizon != "none":
                raise ValueError("Signals with maturity='noise' must use horizon='none'.")
        else:
            if self.horizon == "none":
                raise ValueError(
                    f"Non-noise signal (maturity='{self.maturity}') requires an explicit horizon."
                )
            if self.action == "alert" and self.maturity == "weak_signal":
                raise ValueError(
                    "Do not escalate an unconfirmed 'weak_signal' directly to 'alert'; "
                    "use 'watch' or 'deep_dive'."
                )
        return self

    def fingerprint(self) -> str:
        """Stable deduplication key from canonical source URL (or normalized title+category)."""
        url = self.source_url.strip().lower().rstrip("/")
        if url and url != "unknown":
            raw = f"url:{url}"
        else:
            norm_title = re.sub(r"\s+", " ", self.title.strip().lower())
            raw = f"title:{self.category}:{norm_title}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def format_horizon_signal(signal: HorizonSignal | dict[str, object]) -> str:
    """Serialize a HorizonSignal into canonical, compact `<horizon_signal>` format."""
    obj = signal if isinstance(signal, HorizonSignal) else HorizonSignal.model_validate(signal)
    body = json.dumps(obj.model_dump(), ensure_ascii=False, separators=(", ", ": "))
    return f"{HORIZON_SIGNAL_OPEN}\n{body}\n{HORIZON_SIGNAL_CLOSE}"


def extract_horizon_signals(text: str) -> tuple[list[HorizonSignal], list[str]]:
    """Extract and validate all `<horizon_signal>` JSON blocks from assistant output."""
    signals: list[HorizonSignal] = []
    errors: list[str] = []

    for match in _HORIZON_SIGNAL_RE.finditer(text):
        raw_json = match.group(1)
        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON inside <horizon_signal>: {exc}")
            continue
        try:
            signals.append(HorizonSignal.model_validate(data))
        except Exception as exc:
            errors.append(f"Invalid HorizonSignal schema: {exc}")

    open_count = text.count(HORIZON_SIGNAL_OPEN)
    close_count = text.count(HORIZON_SIGNAL_CLOSE)
    if open_count != close_count or (
        open_count > 0 and len(signals) + len(errors) < open_count
    ):
        errors.append("Malformed or unclosed <horizon_signal> tag detected.")

    return signals, errors


def strip_horizon_signals(text: str) -> str:
    """Remove all `<horizon_signal>...</horizon_signal>` blocks and return leftover prose."""
    return _HORIZON_SIGNAL_RE.sub("", text).strip()
