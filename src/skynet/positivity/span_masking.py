"""Token-level sequence alignment and strictly non-negative corrective span weighting.

Implements the "Positivity Principle":
- No negative gradients or punishment terms are ever computed on wrong draft tokens.
- Instead, the wrong draft sequence is aligned against the exact minimal corrected target
  token sequence.
- Positive cross-entropy weight (w = correction_weight > 0) is focused directly on:
    1. Inserted / replaced tokens in the corrected target sequence.
    2. Deletion-boundary tokens (e.g. jumping straight into a tool call instead of
       sycophantic opening fluff, or emitting EOS instead of trailing chatter).
- Already-correct tokens receive a gentle positive anchor weight (w = anchor_weight >= 0)
  so existing capabilities remain stable without bloating or distorting the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Sequence

from skynet.config import PositivityLossConfig


@dataclass(frozen=True)
class SpanAlignmentResult:
    """Result of aligning an optional wrong draft against a corrected target token sequence."""

    target_weights: list[float]
    corrected_spans: list[tuple[int, int]]
    deleted_boundaries: list[int]
    corrected_token_count: int
    anchor_token_count: int
    is_corrective: bool

    @property
    def total_target_tokens(self) -> int:
        return len(self.target_weights)


@dataclass(frozen=True)
class TrainingSequence:
    """Tokenized causal-LM training example aligned 1-to-1 across ids, labels, and weights."""

    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    token_weights: list[float]
    prompt_len: int
    target_len: int
    corrected_token_count: int
    anchor_token_count: int
    is_corrective: bool


def compute_corrective_span_weights(
    target_ids: Sequence[int],
    draft_ids: Sequence[int] | None = None,
    config: PositivityLossConfig | None = None,
) -> SpanAlignmentResult:
    """Compute strictly non-negative per-token weights for *target_ids*.

    Args:
        target_ids: The desired, minimal, factual target token IDs (typically ending in EOS).
        draft_ids: Optional erroneous or bloated token IDs produced by the model before
            correction. If ``None``, all target tokens receive ``pure_positive_weight``.
        config: Weighting hyperparameters (all strictly >= 0).

    Returns:
        SpanAlignmentResult with weights of the exact same length as ``target_ids``.
    """
    cfg = config or PositivityLossConfig()
    n_target = len(target_ids)
    if n_target == 0:
        return SpanAlignmentResult(
            target_weights=[],
            corrected_spans=[],
            deleted_boundaries=[],
            corrected_token_count=0,
            anchor_token_count=0,
            is_corrective=draft_ids is not None,
        )

    if draft_ids is None:
        w = float(cfg.pure_positive_weight)
        return SpanAlignmentResult(
            target_weights=[w] * n_target,
            corrected_spans=[(0, n_target)],
            deleted_boundaries=[],
            corrected_token_count=n_target,
            anchor_token_count=0,
            is_corrective=False,
        )

    # autojunk=False is critical: JSON brackets, quotes, and whitespace repeat frequently
    # in tool calls and must NOT be treated as alignment junk.
    matcher = SequenceMatcher(None, list(draft_ids), list(target_ids), autojunk=False)
    weights = [float(cfg.anchor_weight)] * n_target
    corrected_spans: list[tuple[int, int]] = []
    deleted_boundaries: list[int] = []
    corrected_mask = [False] * n_target

    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "insert"):
            if j2 > j1:
                corrected_spans.append((j1, j2))
                for idx in range(j1, j2):
                    weights[idx] = float(cfg.correction_weight)
                    corrected_mask[idx] = True
        elif tag == "delete":
            # Draft contained unwanted/sycophantic/bloated tokens that were removed.
            # Without punishing the deleted tokens, boost the immediate next valid target
            # token (or final EOS if deletion occurred at the end) so the model learns
            # to transition straight to the concise target or terminate cleanly.
            if cfg.boundary_boost_tokens > 0:
                if j1 < n_target:
                    end = min(n_target, j1 + cfg.boundary_boost_tokens)
                    for idx in range(j1, end):
                        weights[idx] = max(weights[idx], float(cfg.correction_weight))
                        corrected_mask[idx] = True
                    deleted_boundaries.append(j1)
                else:
                    # Trailing fluff removed -> reinforce stopping on the final token (EOS).
                    last_idx = n_target - 1
                    weights[last_idx] = max(weights[last_idx], float(cfg.correction_weight))
                    corrected_mask[last_idx] = True
                    deleted_boundaries.append(last_idx)

    # Guarantee positivity invariant at runtime.
    for w in weights:
        if w < 0.0:
            raise ValueError(f"Positivity invariant violated: negative token weight {w}")

    corrected_count = sum(1 for flag in corrected_mask if flag)
    anchor_count = n_target - corrected_count
    return SpanAlignmentResult(
        target_weights=weights,
        corrected_spans=corrected_spans,
        deleted_boundaries=deleted_boundaries,
        corrected_token_count=corrected_count,
        anchor_token_count=anchor_count,
        is_corrective=True,
    )


def build_training_sequence(
    prompt_ids: Sequence[int],
    target_ids: Sequence[int],
    *,
    draft_ids: Sequence[int] | None = None,
    eos_token_id: int | None = None,
    max_seq_len: int = 2048,
    config: PositivityLossConfig | None = None,
) -> TrainingSequence:
    """Assemble a causal-LM training sequence with prompt masking and corrective span weights.

    If ``prompt + target`` exceeds ``max_seq_len``, prompt tokens are trimmed from the left
    first so the corrected target tokens remain intact.
    """
    prompt = list(prompt_ids)
    target = list(target_ids)
    draft = list(draft_ids) if draft_ids is not None else None

    if eos_token_id is not None:
        if not target or target[-1] != eos_token_id:
            target.append(eos_token_id)
        if draft is not None and (not draft or draft[-1] != eos_token_id):
            draft.append(eos_token_id)

    alignment = compute_corrective_span_weights(target, draft_ids=draft, config=config)
    target_weights = list(alignment.target_weights)

    if len(target) >= max_seq_len:
        # Extreme fallback: keep at least 1 prompt token if available so shift_logits has context.
        keep_prompt = min(len(prompt), 1)
        prompt = prompt[-keep_prompt:] if keep_prompt else []
        target = target[: max_seq_len - len(prompt)]
        target_weights = target_weights[: len(target)]
    elif len(prompt) + len(target) > max_seq_len:
        allowed_prompt = max_seq_len - len(target)
        prompt = prompt[-allowed_prompt:] if allowed_prompt > 0 else []

    input_ids = prompt + target
    attention_mask = [1] * len(input_ids)
    labels = [-100] * len(prompt) + target
    token_weights = [0.0] * len(prompt) + target_weights

    # Recount after any truncation.
    cfg = config or PositivityLossConfig()
    if alignment.is_corrective:
        corrected_count = sum(
            1 for w in target_weights if w >= float(cfg.correction_weight) - 1e-9 and w > 0.0
        )
        anchor_count = len(target_weights) - corrected_count
    else:
        corrected_count = len(target_weights)
        anchor_count = 0

    return TrainingSequence(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        token_weights=token_weights,
        prompt_len=len(prompt),
        target_len=len(target),
        corrected_token_count=corrected_count,
        anchor_token_count=anchor_count,
        is_corrective=alignment.is_corrective,
    )


def format_span_diff_preview(
    draft_text: str | None,
    target_text: str,
    config: PositivityLossConfig | None = None,
) -> str:
    """Render a human-readable word/token-level preview of how Positivity weights apply."""
    cfg = config or PositivityLossConfig()
    if not draft_text:
        return f"[POSITIVE w={cfg.pure_positive_weight:.2f}] {target_text}"

    draft_tokens = draft_text.split()
    target_tokens = target_text.split()
    matcher = SequenceMatcher(None, draft_tokens, target_tokens, autojunk=False)
    parts: list[str] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            chunk = " ".join(target_tokens[j1:j2])
            parts.append(f"[ANCHOR w={cfg.anchor_weight:.2f}: {chunk}]")
        elif tag == "replace":
            old = " ".join(draft_tokens[i1:i2])
            new = " ".join(target_tokens[j1:j2])
            parts.append(
                f"[CORRECTED w={cfg.correction_weight:.2f}: {new} "
                f"(replaces '{old}', 0 penalty)]"
            )
        elif tag == "insert":
            new = " ".join(target_tokens[j1:j2])
            parts.append(f"[INSERTED w={cfg.correction_weight:.2f}: {new}]")
        elif tag == "delete":
            removed = " ".join(draft_tokens[i1:i2])
            parts.append(f"[OMITTED FLUFF '{removed}' -> boundary boost, 0 penalty]")

    return " ".join(parts)
