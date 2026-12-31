"""End-to-end CPU PyTorch + PEFT smoke test for Positivity span training & zero-bloat merge.

Runs completely offline without downloading external weights by instantiating a tiny
GPT-2 CausalLM (~160k params) + a compact byte-level tokenizer.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel  # noqa: E402

from skynet.config import LoRAConfig, PositivityLossConfig, TrainingConfig  # noqa: E402
from skynet.positivity.loss import compute_positivity_span_loss  # noqa: E402
from skynet.positivity.merge import count_model_parameters  # noqa: E402
from skynet.positivity.trainer import train_positivity_model  # noqa: E402


class _ByteTokenizer:
    """Minimal byte-level tokenizer (vocab 258) for fast offline CPU smoke tests."""

    def __init__(self) -> None:
        self.eos_token_id = 256
        self.pad_token_id = 257
        self.eos_token = "<eos>"
        self.pad_token = "<pad>"
        self.chat_template = None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        raw = bytes(i for i in ids if 0 <= i < 256)
        return raw.decode("utf-8", errors="ignore")

    def save_pretrained(self, save_directory: str) -> None:
        out = Path(save_directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / "byte_tokenizer.json").write_text(
            json.dumps({"eos_token_id": self.eos_token_id, "pad_token_id": self.pad_token_id}),
            encoding="utf-8",
        )


def test_loss_forbids_negative_weights_and_focuses_on_corrected_span() -> None:
    torch.manual_seed(0)
    logits = torch.randn(1, 6, 32, requires_grad=True)
    labels = torch.tensor([[-100, -100, 3, 4, 5, 6]])

    with pytest.raises(ValueError, match="Positivity invariant violated"):
        compute_positivity_span_loss(
            logits,
            labels,
            torch.tensor([[0.0, 0.0, 1.0, -0.5, 1.0, 1.0]]),
        )

    weights = torch.tensor([[0.0, 0.0, 0.15, 1.0, 0.15, 1.0]])
    out = compute_positivity_span_loss(logits, labels, weights, correction_threshold=0.5)
    assert out.loss.item() > 0.0
    assert out.active_tokens == 4
    assert out.corrected_tokens == 2
    assert out.anchor_tokens == 2
    out.loss.backward()
    assert logits.grad is not None
    # Prompt position 0 only predicts position 1 (label=-100) -> exact zero gradient!
    assert torch.allclose(logits.grad[:, 0, :], torch.zeros_like(logits.grad[:, 0, :]))


def test_end_to_end_cpu_positivity_train_and_zero_bloat_merge(tmp_path: Path) -> None:
    # Build tiny local base checkpoint (~160k params)
    base_dir = tmp_path / "base_model"
    gpt_cfg = GPT2Config(
        vocab_size=258,
        n_positions=512,
        n_embd=64,
        n_layer=2,
        n_head=4,
        eos_token_id=256,
        pad_token_id=257,
    )
    torch.manual_seed(42)
    base_model = GPT2LMHeadModel(gpt_cfg)
    base_params = count_model_parameters(base_model)
    base_model.save_pretrained(str(base_dir), safe_serialization=True)

    # Create small corrective JSONL dataset (using real Windows-MCP tool calls)
    train_file = tmp_path / "train.jsonl"
    records = [
        {
            "id": "smoke-1",
            "messages": [{"role": "user", "content": "Open Notepad"}],
            "draft": 'Gerne!\n<tool_call>\n{"name": "App", "arguments": {"mode": "open", "name": "Notepad"}}\n</tool_call>',
            "target": '<tool_call>\n{"name": "App", "arguments": {"mode": "launch", "name": "Notepad"}}\n</tool_call>',
            "source": "human_correction",
        },
        {
            "id": "smoke-2",
            "messages": [{"role": "user", "content": "Check clipboard"}],
            "draft": None,
            "target": '<tool_call>\n{"name": "Clipboard", "arguments": {"mode": "get"}}\n</tool_call>',
            "source": "seed",
        },
    ]
    train_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    adapter_dir = tmp_path / "adapter"
    merged_dir = tmp_path / "merged"
    tok = _ByteTokenizer()

    train_model = AutoModelForCausalLM.from_pretrained(str(base_dir))
    merge_base = AutoModelForCausalLM.from_pretrained(str(base_dir))

    cfg = TrainingConfig(
        base_model=str(base_dir),
        train_files=[str(train_file)],
        output_dir=str(adapter_dir),
        merged_output_dir=str(merged_dir),
        max_seq_len=512,
        epochs=6,
        batch_size=2,
        grad_accum_steps=1,
        learning_rate=5e-3,
        precision="fp32",
        use_4bit=False,
        gradient_checkpointing=False,
        merge_after_train=True,
        positivity=PositivityLossConfig(correction_weight=1.0, anchor_weight=0.15),
        lora=LoRAConfig(r=4, lora_alpha=8, target_modules=["c_attn", "c_proj"]),
    )

    report = train_positivity_model(
        cfg,
        model_override=train_model,
        tokenizer_override=tok,
        merge_base_model_override=merge_base,
    )

    assert report.accepted_examples == 2
    assert report.rejected_examples == 0
    assert report.corrective_examples == 1
    assert report.pure_positive_examples == 1
    assert report.total_corrected_tokens > 0
    assert report.total_anchor_tokens > 0
    assert report.final_loss < report.initial_loss

    assert report.merge_report is not None
    assert report.merge_report["base_param_count"] == base_params
    assert report.merge_report["merged_param_count"] == base_params
    assert report.merge_report["param_delta"] == 0

    # Reload merged checkpoint and confirm clean inference without PEFT wrapper
    reloaded = AutoModelForCausalLM.from_pretrained(str(merged_dir))
    assert count_model_parameters(reloaded) == base_params
    sample_ids = torch.tensor([[10, 20, 30, 40]])
    with torch.no_grad():
        logits = reloaded(sample_ids).logits
    assert logits.shape == (1, 4, 258)
