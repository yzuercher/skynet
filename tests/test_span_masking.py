"""Tests for Positivity corrective token-span weighting and sequence alignment."""

from __future__ import annotations

import pytest

from skynet.config import PositivityLossConfig
from skynet.positivity.span_masking import (
    build_training_sequence,
    compute_corrective_span_weights,
    format_span_diff_preview,
)


def test_pure_positive_example_assigns_uniform_positive_weights() -> None:
    cfg = PositivityLossConfig(pure_positive_weight=1.0, anchor_weight=0.15)
    res = compute_corrective_span_weights([10, 20, 30, 99], draft_ids=None, config=cfg)

    assert not res.is_corrective
    assert res.target_weights == [1.0, 1.0, 1.0, 1.0]
    assert res.corrected_token_count == 4
    assert res.anchor_token_count == 0
    assert all(w >= 0.0 for w in res.target_weights)


def test_corrective_span_focuses_weight_on_replaced_tokens_only() -> None:
    cfg = PositivityLossConfig(correction_weight=1.0, anchor_weight=0.15)
    # Draft had wrong arg token 40 -> corrected to 42; surrounding tokens match.
    draft = [10, 20, 40, 50, 99]
    target = [10, 20, 42, 50, 99]

    res = compute_corrective_span_weights(target, draft_ids=draft, config=cfg)

    assert res.is_corrective
    assert res.target_weights == [0.15, 0.15, 1.0, 0.15, 0.15]
    assert res.corrected_spans == [(2, 3)]
    assert res.corrected_token_count == 1
    assert res.anchor_token_count == 4
    assert all(w >= 0.0 for w in res.target_weights)


def test_deletion_boundary_boost_handles_opening_and_trailing_bloat_without_punishment() -> None:
    cfg = PositivityLossConfig(
        correction_weight=1.0,
        anchor_weight=0.15,
        boundary_boost_tokens=1,
    )
    # Draft had opening fluff [1, 2, 3] and trailing fluff [80, 81] before EOS (99).
    draft = [1, 2, 3, 10, 20, 30, 80, 81, 99]
    target = [10, 20, 30, 99]

    res = compute_corrective_span_weights(target, draft_ids=draft, config=cfg)

    # Index 0 (token 10) gets boosted to skip opening fluff;
    # Index 3 (EOS 99) gets boosted to stop cleanly instead of trailing fluff!
    assert res.target_weights == [1.0, 0.15, 0.15, 1.0]
    assert res.deleted_boundaries == [0, 3]
    assert all(w >= 0.0 for w in res.target_weights)


def test_build_training_sequence_masks_prompt_and_preserves_target_under_truncation() -> None:
    cfg = PositivityLossConfig(correction_weight=1.0, anchor_weight=0.2)
    prompt = [1, 2, 3, 4, 5, 6, 7, 8]
    draft = [10, 11, 12]
    target = [10, 99, 12]

    seq = build_training_sequence(
        prompt,
        target,
        draft_ids=draft,
        eos_token_id=255,
        max_seq_len=7,  # target + eos = 4 tokens -> prompt trims to last 3 tokens [6, 7, 8]
        config=cfg,
    )

    assert seq.input_ids == [6, 7, 8, 10, 99, 12, 255]
    assert seq.labels == [-100, -100, -100, 10, 99, 12, 255]
    assert seq.token_weights == [0.0, 0.0, 0.0, 0.2, 1.0, 0.2, 0.2]
    assert seq.prompt_len == 3
    assert seq.target_len == 4


def test_span_diff_preview_mentions_zero_penalty() -> None:
    preview = format_span_diff_preview(
        'Gerne! {"name": "App", "arguments": {"mode": "open"}}',
        '{"name": "App", "arguments": {"mode": "launch"}}',
    )
    assert "0 penalty" in preview
    assert "CORRECTED" in preview


def test_negative_weight_rejected_by_config() -> None:
    with pytest.raises(Exception):
        PositivityLossConfig(anchor_weight=-0.1)
    with pytest.raises(Exception):
        PositivityLossConfig(correction_weight=-1.0)


def test_pure_positive_span_sgd_fixes_wrong_token_without_negative_weights() -> None:
    """Numerical check (no torch required): pure positive cross-entropy fixes a wrong token."""
    import math

    # Toy 4-token vocabulary: draft chose token 1 (wrong), correction chooses token 2.
    # Position 0 is an anchor token (already correct = token 0, weight 0.15).
    # Position 1 is a corrected token (target = token 2, weight 1.0).
    target = [0, 2]
    draft = [0, 1]
    alignment = compute_corrective_span_weights(
        target,
        draft_ids=draft,
        config=PositivityLossConfig(correction_weight=1.0, anchor_weight=0.15),
    )
    assert alignment.target_weights == [0.15, 1.0]

    # Initial logits strongly prefer wrong token 1 at position 1.
    logits = [[2.0, 0.0, 0.0, 0.0], [0.0, 3.0, -1.0, 0.0]]

    def _softmax(row: list[float]) -> list[float]:
        m = max(row)
        exps = [math.exp(v - m) for v in row]
        s = sum(exps)
        return [e / s for e in exps]

    def _nll(row: list[float], y: int) -> float:
        return -math.log(max(1e-12, _softmax(row)[y]))

    init_corr_nll = _nll(logits[1], target[1])
    lr = 0.8
    w_sum = sum(alignment.target_weights)

    for _ in range(25):
        for pos, (y, w) in enumerate(zip(target, alignment.target_weights)):
            assert w >= 0.0
            probs = _softmax(logits[pos])
            for tok_id in range(len(probs)):
                # Exact gradient of (w / w_sum) * (-log p(y)) wrt logit[tok_id]
                grad = (w / w_sum) * (probs[tok_id] - (1.0 if tok_id == y else 0.0))
                logits[pos][tok_id] -= lr * grad

    final_corr_nll = _nll(logits[1], target[1])
    assert final_corr_nll < init_corr_nll * 0.1
    assert logits[1][2] > logits[1][1]  # Corrected token now wins cleanly
    assert logits[0][0] > max(logits[0][1:])  # Anchor token stayed intact


def test_resolve_local_model_path_prefers_local_download(tmp_path) -> None:
    from skynet.config import TrainingConfig, resolve_local_model_path

    cfg = TrainingConfig()
    assert cfg.base_model == "Qwen/Qwen2.5-7B-Instruct"
    assert cfg.use_4bit is False

    # Not downloaded yet -> returns original HuggingFace repo ID
    assert (
        resolve_local_model_path("Qwen/Qwen2.5-7B-Instruct", models_root=tmp_path)
        == "Qwen/Qwen2.5-7B-Instruct"
    )

    # Once downloaded under models/Qwen2.5-7B-Instruct -> resolves to local path
    local_dir = tmp_path / "Qwen2.5-7B-Instruct"
    local_dir.mkdir()
    (local_dir / "config.json").write_text("{}", encoding="utf-8")
    assert (
        resolve_local_model_path("Qwen/Qwen2.5-7B-Instruct", models_root=tmp_path)
        == str(local_dir)
    )


