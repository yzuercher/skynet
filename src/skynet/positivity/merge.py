"""Zero-bloat LoRA merger: folds adapter deltas directly back into base weights.

Guarantees:
1. Merged parameter count == Base parameter count (0 added parameters).
2. Merged disk footprint stays bounded relative to the base checkpoint.
3. Never merges into quantized 4-bit weights (loads clean full/bf16/fp16 base weights).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


class ParameterBloatError(RuntimeError):
    """Raised when a merged model violates the zero-parameter-bloat invariant."""


@dataclass(frozen=True)
class MergeReport:
    """Audit artifact proving zero parameter bloat after folding LoRA into base weights."""

    base_model: str
    adapter_path: str
    output_dir: str
    base_param_count: int
    merged_param_count: int
    param_delta: int
    base_disk_bytes: int | None
    merged_disk_bytes: int
    disk_growth_ratio: float | None
    dtype: str


def count_model_parameters(model: Any) -> int:
    """Return exact total parameter count of a PyTorch module."""
    return sum(int(p.numel()) for p in model.parameters())


def _directory_weight_bytes(path: Path) -> int:
    total = 0
    for ext in ("*.safetensors", "*.bin", "*.pt"):
        for file in path.glob(ext):
            if file.is_file():
                total += file.stat().st_size
    return total


def _resolve_dtype(precision: str, use_cuda: bool) -> Any:
    import torch

    if not use_cuda and precision in ("bf16", "fp16"):
        return torch.float32
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return torch.float32


def merge_lora_without_bloat(
    base_model: str | Path,
    adapter_path: str | Path,
    output_dir: str | Path,
    *,
    precision: str = "bf16",
    max_disk_growth_ratio: float = 1.05,
    base_model_override: Any | None = None,
    tokenizer_override: Any | None = None,
) -> MergeReport:
    """Fold a trained LoRA adapter into the base weights and assert zero parameter bloat."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from skynet.config import resolve_local_model_path, transformers_dtype_kwargs

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    adapter_dir = Path(adapter_path)

    use_cuda = torch.cuda.is_available()
    dtype = _resolve_dtype(precision, use_cuda=use_cuda)

    resolved_base = resolve_local_model_path(base_model)
    base_path = Path(resolved_base)
    base_disk_bytes = _directory_weight_bytes(base_path) if base_path.is_dir() else None
    if base_disk_bytes == 0:
        base_disk_bytes = None

    if base_model_override is not None:
        model = base_model_override
    else:
        model = AutoModelForCausalLM.from_pretrained(
            resolved_base,
            low_cpu_mem_usage=True,
            **transformers_dtype_kwargs(dtype),
        )

    base_param_count = count_model_parameters(model)

    peft_model = PeftModel.from_pretrained(model, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged_param_count = count_model_parameters(merged)
    param_delta = merged_param_count - base_param_count

    if param_delta != 0:
        raise ParameterBloatError(
            f"Zero-bloat invariant violated: merged model has {merged_param_count:,} params "
            f"vs base {base_param_count:,} (delta={param_delta:+,})."
        )

    merged.save_pretrained(str(out_path), safe_serialization=True)

    if tokenizer_override is not None:
        tokenizer_override.save_pretrained(str(out_path))
    else:
        tok_source = adapter_dir if (adapter_dir / "tokenizer_config.json").exists() else resolved_base
        tokenizer = AutoTokenizer.from_pretrained(str(tok_source))
        tokenizer.save_pretrained(str(out_path))

    merged_disk_bytes = _directory_weight_bytes(out_path)
    growth_ratio: float | None = None
    if base_disk_bytes is not None and base_disk_bytes > 0:
        growth_ratio = merged_disk_bytes / base_disk_bytes
        if growth_ratio > max_disk_growth_ratio:
            raise ParameterBloatError(
                f"Disk bloat limit exceeded: merged weights ({merged_disk_bytes:,} B) grew "
                f"by {growth_ratio:.3f}x vs base ({base_disk_bytes:,} B), "
                f"max allowed={max_disk_growth_ratio:.3f}x."
            )

    report = MergeReport(
        base_model=str(base_model),
        adapter_path=str(adapter_dir),
        output_dir=str(out_path),
        base_param_count=base_param_count,
        merged_param_count=merged_param_count,
        param_delta=param_delta,
        base_disk_bytes=base_disk_bytes,
        merged_disk_bytes=merged_disk_bytes,
        disk_growth_ratio=growth_ratio,
        dtype=str(dtype),
    )
    (out_path / "merge_report.json").write_text(
        json.dumps(asdict(report), indent=2), encoding="utf-8"
    )
    return report
