"""Dataset preparation, replay mixing, and padding collator for Positivity span training."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

from skynet.config import AntiBloatFilterConfig, PositivityLossConfig
from skynet.correction.filters import FilterVerdict, validate_training_target
from skynet.correction.store import ChatMessage, CorrectionRecord, load_records
from skynet.mcp_bridge.format import build_system_prompt
from skynet.positivity.span_masking import TrainingSequence, build_training_sequence


class TokenizerLike(Protocol):
    """Minimal tokenizer interface compatible with HuggingFace tokenizers and test stubs."""

    eos_token_id: int | None
    pad_token_id: int | None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]: ...


@dataclass(frozen=True)
class DatasetReport:
    """Audit summary of dataset filtering and token-span statistics."""

    total_loaded: int
    accepted: int
    rejected: int
    corrective_examples: int
    pure_positive_examples: int
    replay_examples: int
    total_target_tokens: int
    total_corrected_tokens: int
    total_anchor_tokens: int
    rejection_samples: list[tuple[str, list[str]]] = field(default_factory=list)


def render_prompt(messages: Sequence[ChatMessage], tokenizer: Any | None = None) -> str:
    """Render conversation prefix up to the assistant generation prompt.

    Automatically prepends the concise, anti-sycophancy Windows-MCP system prompt when
    the record does not specify a custom system message.
    """
    rendered_msgs: list[dict[str, str]] = []
    has_system = any(m.role == "system" for m in messages)
    if not has_system:
        rendered_msgs.append({"role": "system", "content": build_system_prompt()})

    for msg in messages:
        # Some chat templates only know system/user/assistant; map tool observations cleanly.
        role = msg.role
        content = msg.content
        if role == "tool":
            rendered_msgs.append({"role": "user", "content": f"<tool_response>\n{content}\n</tool_response>"})
        else:
            rendered_msgs.append({"role": role, "content": content})

    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        try:
            return str(
                tokenizer.apply_chat_template(
                    rendered_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        except Exception:
            pass

    # Deterministic ChatML fallback (compatible with Qwen and custom/test tokenizers)
    chunks = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in rendered_msgs]
    chunks.append("<|im_start|>assistant\n")
    return "".join(chunks)


def _extract_grounding_source(messages: Sequence[ChatMessage]) -> str | None:
    """Collect raw source text from `<source_document>` or tool outputs for grounding checks."""
    chunks: list[str] = []
    for msg in messages:
        if "<source_document>" in msg.content or msg.role == "tool":
            chunks.append(msg.content)
    return "\n".join(chunks) if chunks else None


def filter_and_mix_records(
    train_files: Sequence[str | Path],
    *,
    replay_files: Sequence[str | Path] = (),
    replay_ratio: float = 0.2,
    filter_config: AntiBloatFilterConfig | None = None,
    tokenizer: TokenizerLike | None = None,
    seed: int = 42,
) -> tuple[list[CorrectionRecord], DatasetReport]:
    """Load, validate through AntiBloatFilter, and deterministically mix replay anchors."""
    token_counter = (
        (lambda text: len(tokenizer.encode(text, add_special_tokens=False)))
        if tokenizer is not None
        else None
    )

    primary_raw = load_records(list(train_files), deduplicate=True)
    accepted_primary: list[CorrectionRecord] = []
    rejections: list[tuple[str, list[str]]] = []

    for rec in primary_raw:
        verdict: FilterVerdict = validate_training_target(
            rec.target,
            draft_text=rec.draft,
            source_text=_extract_grounding_source(rec.messages),
            allow_expansion=rec.allow_expansion,
            config=filter_config,
            token_counter=token_counter,
        )
        if verdict.accepted:
            accepted_primary.append(rec)
        else:
            rejections.append((rec.id, verdict.reasons))

    replay_selected: list[CorrectionRecord] = []
    if replay_files and replay_ratio > 0.0 and accepted_primary:
        primary_keys = {r.dedup_key() for r in accepted_primary}
        replay_raw = load_records(list(replay_files), deduplicate=True)
        valid_replay: list[CorrectionRecord] = []
        for rec in replay_raw:
            if rec.dedup_key() in primary_keys:
                continue
            verdict = validate_training_target(
                rec.target,
                draft_text=rec.draft,
                source_text=_extract_grounding_source(rec.messages),
                allow_expansion=rec.allow_expansion,
                config=filter_config,
                token_counter=token_counter,
            )
            if verdict.accepted:
                valid_replay.append(rec.model_copy(update={"source": "replay"}))

        max_replay = max(1, int(round(len(accepted_primary) * replay_ratio)))
        rng = random.Random(seed)
        rng.shuffle(valid_replay)
        replay_selected = valid_replay[:max_replay]

    combined = accepted_primary + replay_selected
    corrective_count = sum(1 for r in combined if r.draft is not None)
    pure_positive_count = len(combined) - corrective_count

    report = DatasetReport(
        total_loaded=len(primary_raw),
        accepted=len(accepted_primary),
        rejected=len(rejections),
        corrective_examples=corrective_count,
        pure_positive_examples=pure_positive_count,
        replay_examples=len(replay_selected),
        total_target_tokens=0,
        total_corrected_tokens=0,
        total_anchor_tokens=0,
        rejection_samples=rejections[:25],
    )
    return combined, report


def tokenize_records(
    records: Sequence[CorrectionRecord],
    tokenizer: TokenizerLike,
    *,
    max_seq_len: int = 2048,
    loss_config: PositivityLossConfig | None = None,
) -> tuple[list[TrainingSequence], int, int, int]:
    """Tokenize validated CorrectionRecords into aligned TrainingSequences."""
    sequences: list[TrainingSequence] = []
    total_target = 0
    total_corrected = 0
    total_anchor = 0

    eos_id = getattr(tokenizer, "eos_token_id", None)
    for rec in records:
        prompt_text = render_prompt(rec.messages, tokenizer=tokenizer)
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        target_ids = tokenizer.encode(rec.target.strip(), add_special_tokens=False)
        draft_ids = (
            tokenizer.encode(rec.draft.strip(), add_special_tokens=False)
            if rec.draft is not None
            else None
        )

        seq = build_training_sequence(
            prompt_ids,
            target_ids,
            draft_ids=draft_ids,
            eos_token_id=eos_id,
            max_seq_len=max_seq_len,
            config=loss_config,
        )
        sequences.append(seq)
        total_target += seq.target_len
        total_corrected += seq.corrected_token_count
        total_anchor += seq.anchor_token_count

    return sequences, total_target, total_corrected, total_anchor


class PositivityDataset:
    """PyTorch-compatible Dataset wrapping pre-tokenized Positivity TrainingSequences."""

    def __init__(self, sequences: Sequence[TrainingSequence]) -> None:
        self.sequences = list(sequences)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        seq = self.sequences[idx]
        return {
            "input_ids": seq.input_ids,
            "attention_mask": seq.attention_mask,
            "labels": seq.labels,
            "token_weights": seq.token_weights,
        }


class PositivityDataCollator:
    """Right-pads batches while setting padded labels to -100 and padded weights to 0.0."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        labels: list[list[int]] = []
        token_weights: list[list[float]] = []

        for item in batch:
            pad_n = max_len - len(item["input_ids"])
            input_ids.append(list(item["input_ids"]) + [self.pad_token_id] * pad_n)
            attention_mask.append(list(item["attention_mask"]) + [0] * pad_n)
            labels.append(list(item["labels"]) + [-100] * pad_n)
            token_weights.append(list(item["token_weights"]) + [0.0] * pad_n)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "token_weights": torch.tensor(token_weights, dtype=torch.float32),
        }
