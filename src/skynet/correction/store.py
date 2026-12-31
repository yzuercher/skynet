"""JSONL storage schemas for positive examples, corrective pairs, and agent trajectories."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ChatMessage(BaseModel):
    """Single message turn in a Windows-MCP conversation."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str


class CorrectionRecord(BaseModel):
    """Single training example for Positivity training.

    - If ``draft`` is ``None``, this is a clean positive demonstration (uniform positive weight).
    - If ``draft`` is set, the trainer computes token-level alignment between ``draft`` and
      ``target`` and focuses positive cross-entropy weight on the corrected spans (0 penalty).
    """

    id: str = Field(default="")
    messages: list[ChatMessage]
    target: str
    draft: str | None = None
    source: Literal["seed", "human_correction", "verified_trajectory", "auto_fix", "replay"] = (
        "seed"
    )
    allow_expansion: bool = False
    tags: list[str] = Field(default_factory=list)
    notes: str | None = None
    created_at: str = Field(default_factory=_utc_now_iso)

    def ensure_id(self) -> "CorrectionRecord":
        if self.id:
            return self
        digest = hashlib.sha256(
            json.dumps(
                {
                    "messages": [m.model_dump() for m in self.messages],
                    "target": self.target,
                    "draft": self.draft,
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()[:12]
        return self.model_copy(update={"id": f"pos-{digest}"})

    def dedup_key(self) -> str:
        return hashlib.sha256(
            json.dumps(
                {
                    "messages": [m.model_dump() for m in self.messages],
                    "target": self.target.strip(),
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()


class TrajectoryStep(BaseModel):
    """Recorded assistant action and Windows-MCP observation from a live agent run."""

    step_index: int
    prompt_messages: list[ChatMessage]
    model_output: str
    tool_name: str | None = None
    tool_arguments: dict[str, Any] | None = None
    tool_result: str | None = None
    tool_error: str | None = None
    reviewed: bool = False


class TrajectoryRecord(BaseModel):
    """Full recorded execution episode against Windows-MCP."""

    run_id: str
    task: str
    model: str
    steps: list[TrajectoryStep] = Field(default_factory=list)
    succeeded: bool | None = None
    created_at: str = Field(default_factory=_utc_now_iso)


def load_records(paths: list[str | Path], *, deduplicate: bool = True) -> list[CorrectionRecord]:
    """Load CorrectionRecords from one or more JSONL files."""
    records: list[CorrectionRecord] = []
    seen: set[str] = set()
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            text = line.strip()
            if not text:
                continue
            try:
                rec = CorrectionRecord.model_validate_json(text).ensure_id()
            except Exception as exc:
                raise ValueError(f"Invalid record in {path}:{line_no}: {exc}") from exc
            key = rec.dedup_key()
            if deduplicate and key in seen:
                continue
            seen.add(key)
            records.append(rec)
    return records


def save_records(path: str | Path, records: list[CorrectionRecord]) -> Path:
    """Write CorrectionRecords to a JSONL file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [rec.ensure_id().model_dump_json() for rec in records]
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out


def append_record(path: str | Path, record: CorrectionRecord) -> CorrectionRecord:
    """Append a single validated CorrectionRecord to a JSONL file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rec = record.ensure_id()
    with out.open("a", encoding="utf-8") as fh:
        fh.write(rec.model_dump_json() + "\n")
    return rec


def load_trajectories(path: str | Path) -> list[TrajectoryRecord]:
    """Load recorded agent trajectories from a JSONL file or directory of JSONL files."""
    target = Path(path)
    files = sorted(target.glob("*.jsonl")) if target.is_dir() else [target]
    trajectories: list[TrajectoryRecord] = []
    for file in files:
        if not file.exists():
            continue
        for line in file.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if text:
                trajectories.append(TrajectoryRecord.model_validate_json(text))
    return trajectories
