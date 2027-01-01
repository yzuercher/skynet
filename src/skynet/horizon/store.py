"""Delta-deduplication state store for Horizon Scanning (`data/horizon/signals.jsonl`).

Ensures the harness reports only genuinely NEW signals or maturity UPGRADES/DOWNGRADES
instead of repeating identical headlines across runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from skynet.horizon.schemas import MATURITY_RANK, HorizonSignal, SignalMaturity

DeltaStatus = Literal["new", "upgraded", "downgraded", "unchanged"]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class StoredHorizonEntry(BaseModel):
    """Persisted record of the latest verified assessment for one signal fingerprint."""

    fingerprint: str
    first_seen_at: str = Field(default_factory=_utc_now_iso)
    last_seen_at: str = Field(default_factory=_utc_now_iso)
    seen_count: int = 1
    signal: HorizonSignal


@dataclass(frozen=True)
class StoredSignalDelta:
    """Outcome of comparing a newly triaged HorizonSignal against historical state."""

    status: DeltaStatus
    fingerprint: str
    previous_maturity: SignalMaturity | None
    signal: HorizonSignal


class HorizonSignalStore:
    """Append/compact JSONL store tracking observed Horizon Scanning signals and deltas."""

    def __init__(self, path: str | Path = "data/horizon/signals.jsonl") -> None:
        self.path = Path(path)
        self._entries: dict[str, StoredHorizonEntry] = {}
        if self.path.exists():
            self._load()

    def _load(self) -> None:
        for line in self.path.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text:
                continue
            entry = StoredHorizonEntry.model_validate_json(text)
            self._entries[entry.fingerprint] = entry

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = [entry.model_dump_json() for entry in self._entries.values()]
        self.path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def get(self, fingerprint: str) -> StoredHorizonEntry | None:
        return self._entries.get(fingerprint)

    def has_url(self, url: str) -> bool:
        norm = url.strip().lower().rstrip("/")
        if not norm or norm == "unknown":
            return False
        for entry in self._entries.values():
            if entry.signal.source_url.strip().lower().rstrip("/") == norm:
                return True
        return False

    def upsert(self, signal: HorizonSignal, *, persist: bool = True) -> StoredSignalDelta:
        """Record *signal* and classify whether it is new, upgraded, downgraded, or unchanged."""
        fp = signal.fingerprint()
        now = _utc_now_iso()
        existing = self._entries.get(fp)

        if existing is None:
            self._entries[fp] = StoredHorizonEntry(
                fingerprint=fp,
                first_seen_at=now,
                last_seen_at=now,
                seen_count=1,
                signal=signal,
            )
            delta = StoredSignalDelta(
                status="new",
                fingerprint=fp,
                previous_maturity=None,
                signal=signal,
            )
        else:
            prev_mat = existing.signal.maturity
            prev_rank = MATURITY_RANK[prev_mat]
            new_rank = MATURITY_RANK[signal.maturity]
            if new_rank > prev_rank:
                status: DeltaStatus = "upgraded"
            elif new_rank < prev_rank:
                status = "downgraded"
            else:
                status = "unchanged"

            self._entries[fp] = StoredHorizonEntry(
                fingerprint=fp,
                first_seen_at=existing.first_seen_at,
                last_seen_at=now,
                seen_count=existing.seen_count + 1,
                signal=signal,
            )
            delta = StoredSignalDelta(
                status=status,
                fingerprint=fp,
                previous_maturity=prev_mat,
                signal=signal,
            )

        if persist:
            self.save()
        return delta

    def all_entries(self) -> list[StoredHorizonEntry]:
        return list(self._entries.values())
