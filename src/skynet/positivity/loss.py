"""Strictly non-negative weighted cross-entropy loss for Positivity training.

Unlike DPO, PPO, or unlikelihood training, this loss NEVER subtracts log-probabilities
or applies negative reward signals. Every active token contributes a non-negative
maximum-likelihood gradient toward the corrected target sequence.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class PositivityLossOutput:
    """Loss tensor plus clean per-span diagnostic metrics."""

    loss: torch.Tensor
    active_tokens: int
    corrected_tokens: int
    anchor_tokens: int
    mean_nll_corrected: float
    mean_nll_anchor: float


def compute_positivity_span_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    token_weights: torch.Tensor,
    *,
    correction_threshold: float = 0.5,
    label_smoothing: float = 0.0,
) -> PositivityLossOutput:
    """Compute strictly non-negative weighted causal-LM cross-entropy loss.

    Args:
        logits: Model output logits of shape ``(B, L, V)``.
        labels: Target token IDs of shape ``(B, L)``, with ``-100`` on prompt/pad positions.
        token_weights: Non-negative per-token weights of shape ``(B, L)`` aligned 1-to-1
            with ``labels``.
        correction_threshold: Weight threshold used purely for telemetry separation between
            high-priority corrected tokens and lower-weight anchor tokens.
        label_smoothing: Optional label smoothing in ``[0.0, 0.2)``.
    """
    if torch.any(token_weights < 0):
        raise ValueError(
            "Positivity invariant violated: token_weights contains negative values. "
            "Punishment / negative gradients are forbidden."
        )

    # Shift for next-token causal prediction: logits[t] predicts labels[t + 1].
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    shift_weights = token_weights[:, 1:].contiguous().to(dtype=shift_logits.dtype)

    valid_mask = shift_labels.ne(-100)
    effective_weights = torch.where(
        valid_mask, shift_weights, torch.zeros_like(shift_weights)
    )

    vocab_size = shift_logits.size(-1)
    per_token_loss = F.cross_entropy(
        shift_logits.view(-1, vocab_size),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
        label_smoothing=label_smoothing,
    ).view_as(shift_labels)

    weight_sum = effective_weights.sum()
    if weight_sum.item() <= 0.0:
        # Degenerate batch with no active target tokens: return zero loss attached to graph.
        zero_loss = shift_logits.sum() * 0.0
        return PositivityLossOutput(
            loss=zero_loss,
            active_tokens=0,
            corrected_tokens=0,
            anchor_tokens=0,
            mean_nll_corrected=0.0,
            mean_nll_anchor=0.0,
        )

    loss = (per_token_loss * effective_weights).sum() / weight_sum

    with torch.no_grad():
        active_mask = valid_mask & effective_weights.gt(0)
        corrected_mask = active_mask & effective_weights.ge(correction_threshold)
        anchor_mask = active_mask & effective_weights.lt(correction_threshold)

        active_count = int(active_mask.sum().item())
        corrected_count = int(corrected_mask.sum().item())
        anchor_count = int(anchor_mask.sum().item())

        mean_corr = (
            float(per_token_loss[corrected_mask].mean().item())
            if corrected_count > 0
            else 0.0
        )
        mean_anch = (
            float(per_token_loss[anchor_mask].mean().item())
            if anchor_count > 0
            else 0.0
        )

    return PositivityLossOutput(
        loss=loss,
        active_tokens=active_count,
        corrected_tokens=corrected_count,
        anchor_tokens=anchor_count,
        mean_nll_corrected=mean_corr,
        mean_nll_anchor=mean_anch,
    )
