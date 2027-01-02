"""Configuration models for Skynet Positivity training, merging, and filtering."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class PositivityLossConfig(BaseModel):
    """Strictly non-negative token-span weighting configuration.

    Every weight is guaranteed >= 0.0 so the trainer never computes a negative
    (punishment) gradient.
    """

    correction_weight: float = Field(
        default=1.0,
        ge=0.0,
        description="Positive loss weight applied to corrected/inserted/replaced tokens.",
    )
    anchor_weight: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description=(
            "Small positive anchor weight on already-correct tokens in a corrected target "
            "to prevent catastrophic forgetting (set to 0.0 for strict span-only updates)."
        ),
    )
    pure_positive_weight: float = Field(
        default=1.0,
        ge=0.0,
        description="Uniform positive weight when no draft exists (clean positive demonstration).",
    )
    boundary_boost_tokens: int = Field(
        default=1,
        ge=0,
        le=8,
        description=(
            "Number of target tokens right after a deleted bloated/wrong draft span "
            "(including EOS) promoted to correction_weight so the model learns to skip fluff "
            "and stop cleanly without negative gradients."
        ),
    )
    label_smoothing: float = Field(
        default=0.0,
        ge=0.0,
        lt=0.2,
        description="Optional mild label smoothing (0.0 recommended for exact tool JSON).",
    )


class AntiBloatFilterConfig(BaseModel):
    """Data hygiene rules that reject human-pleasing filler and verbose bloat."""

    reject_sycophancy: bool = Field(
        default=True,
        description="Block examples containing human-pleasing filler or flattery phrases.",
    )
    reject_tool_narration: bool = Field(
        default=True,
        description="Require tool-call turns to contain only tool call(s) with no wrapper prose.",
    )
    require_valid_mcp_schema: bool = Field(
        default=True,
        description="Validate every emitted tool call against CursorTouch/Windows-MCP schemas.",
    )
    max_target_chars: int = Field(
        default=1800,
        ge=64,
        description="Hard upper bound on target assistant character length.",
    )
    max_target_tokens: int = Field(
        default=384,
        ge=16,
        description="Hard upper bound on target assistant token count.",
    )
    max_tool_turn_tokens: int = Field(
        default=256,
        ge=16,
        description="Tighter token cap for pure tool-call turns.",
    )
    max_expansion_ratio: float = Field(
        default=2.0,
        ge=1.0,
        description=(
            "Warn/reject corrections that expand an already non-trivial draft (>40 chars) "
            "beyond this ratio unless explicitly marked allow_expansion=true."
        ),
    )


class LoRAConfig(BaseModel):
    """Bounded LoRA adapter configuration (merged back after training -> 0 parameter bloat)."""

    r: int = Field(default=16, ge=2, le=128)
    lora_alpha: int = Field(default=32, ge=2, le=256)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=0.5)
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    bias: Literal["none", "all", "lora_only"] = "none"


class TrainingConfig(BaseModel):
    """Complete configuration for a Positivity training & merge round."""

    base_model: str = Field(
        default="Qwen/Qwen2.5-7B-Instruct",
        description="Compact open-weight base model (HF repo ID or local models/ directory).",
    )
    train_files: list[str] = Field(
        default_factory=lambda: ["data/seed_windows_mcp.jsonl"],
        description="JSONL files containing positive demonstrations and corrective pairs.",
    )
    replay_files: list[str] = Field(
        default_factory=list,
        description="Optional verified anchor replay JSONL files to prevent drift across rounds.",
    )
    replay_ratio: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Maximum fraction of replay examples relative to primary training examples.",
    )
    output_dir: str = Field(default="outputs/round_01_qwen25_7b/adapter")
    merged_output_dir: str = Field(default="outputs/round_01_qwen25_7b/merged")

    # Optimization & hardware (Windows NVIDIA CUDA friendly defaults)
    max_seq_len: int = Field(default=2048, ge=128, le=32768)
    epochs: int = Field(default=3, ge=1, le=50)
    batch_size: int = Field(default=1, ge=1, le=128)
    grad_accum_steps: int = Field(default=8, ge=1, le=128)
    learning_rate: float = Field(default=1.0e-4, gt=0.0, lt=1e-1)
    weight_decay: float = Field(default=0.01, ge=0.0, le=0.5)
    warmup_ratio: float = Field(default=0.08, ge=0.0, le=0.5)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    seed: int = Field(default=42)

    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    use_4bit: bool = Field(
        default=False,
        description=(
            "Use pure bf16 LoRA by default on 16-24+ GB Windows GPUs; set true for "
            "4-bit NF4 QLoRA on 8-12 GB VRAM cards (merge always runs in full precision)."
        ),
    )
    gradient_checkpointing: bool = Field(default=True)
    merge_after_train: bool = Field(
        default=True,
        description="Automatically fold LoRA weights back into base model and verify 0 parameter bloat.",
    )
    max_disk_growth_ratio: float = Field(
        default=1.05,
        ge=1.0,
        description="Fail merge verification if merged model bytes exceed base bytes * ratio.",
    )

    positivity: PositivityLossConfig = Field(default_factory=PositivityLossConfig)
    filters: AntiBloatFilterConfig = Field(default_factory=AntiBloatFilterConfig)
    lora: LoRAConfig = Field(default_factory=LoRAConfig)

    @field_validator("train_files")
    @classmethod
    def _non_empty_train_files(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("train_files must contain at least one dataset path.")
        return value


def resolve_local_model_path(model_ref: str | Path, models_root: str | Path = "models") -> str:
    """Prefer a pre-downloaded local directory under ``models/<name>`` when present."""
    ref_str = str(model_ref)
    direct = Path(ref_str)
    if direct.is_dir() and (direct / "config.json").exists():
        return str(direct)

    short_name = ref_str.split("/")[-1]
    candidate = Path(models_root) / short_name
    if candidate.is_dir() and (candidate / "config.json").exists():
        return str(candidate)

    return ref_str


def transformers_dtype_kwargs(dtype: Any, *, version: str | None = None) -> dict[str, Any]:
    """Return ``{"dtype": dtype}`` on transformers >= 4.56, else ``{"torch_dtype": dtype}``."""
    raw = version
    if raw is None:
        try:
            import transformers

            raw = str(getattr(transformers, "__version__", "0.0"))
        except ImportError:
            raw = "0.0"

    parts: list[int] = []
    for token in raw.split(".")[:2]:
        match = re.match(r"^\d+", token.strip())
        parts.append(int(match.group(0)) if match else 0)
    while len(parts) < 2:
        parts.append(0)

    if (parts[0], parts[1]) >= (4, 56):
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


def load_training_config(path: str | Path) -> TrainingConfig:
    """Load a YAML or JSON configuration file into a validated TrainingConfig."""
    cfg_path = Path(path)
    text = cfg_path.read_text(encoding="utf-8")
    if cfg_path.suffix.lower() == ".json":
        raw = json.loads(text) or {}
    else:
        try:
            import yaml
        except ImportError as exc:
            raise ImportError(
                "PyYAML is required to load .yaml config files (`pip install pyyaml`)."
            ) from exc
        raw = yaml.safe_load(text) or {}
    return TrainingConfig.model_validate(raw)
