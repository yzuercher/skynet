"""PyTorch + HuggingFace + PEFT trainer implementing Positivity corrective span-SFT.

Key guarantees:
- Purely non-negative token loss weights (zero negative rewards / zero DPO / zero RLHF).
- Compact LoRA adapter during training (supports Windows NVIDIA CUDA bf16/fp16/4-bit QLoRA
  as well as CPU smoke runs).
- Optional automatic merge back into base weights to guarantee 0 added parameters.
"""

from __future__ import annotations

import gc
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from skynet.config import TrainingConfig, transformers_dtype_kwargs
from skynet.positivity.dataset import (
    PositivityDataCollator,
    PositivityDataset,
    filter_and_mix_records,
    tokenize_records,
)
from skynet.positivity.loss import compute_positivity_span_loss
from skynet.positivity.merge import MergeReport, count_model_parameters, merge_lora_without_bloat


@dataclass(frozen=True)
class TrainingReport:
    """Structured report written after each Positivity training round."""

    base_model: str
    adapter_output_dir: str
    merged_output_dir: str | None
    device: str
    epochs: int
    optimizer_steps: int
    accepted_examples: int
    rejected_examples: int
    corrective_examples: int
    pure_positive_examples: int
    replay_examples: int
    total_target_tokens: int
    total_corrected_tokens: int
    total_anchor_tokens: int
    initial_loss: float
    final_loss: float
    final_corrected_span_nll: float
    final_anchor_span_nll: float
    base_param_count: int
    trainable_lora_params: int
    merge_report: dict[str, Any] | None = None


def _set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_lora_targets(model: Any, configured_targets: list[str]) -> list[str]:
    """Keep configured target module names present in *model*, with safe fallback."""
    module_names = {name.split(".")[-1] for name, _ in model.named_modules()}
    matched = [t for t in configured_targets if t in module_names]
    if matched:
        return matched
    # Fallback for GPT-2 / small smoke test models
    for fallback_group in (["c_attn", "c_proj"], ["query_key_value", "dense"]):
        found = [t for t in fallback_group if t in module_names]
        if found:
            return found
    raise ValueError(
        f"None of the configured LoRA target_modules {configured_targets} exist in model. "
        f"Available leaf module names sample: {sorted(module_names)[:20]}"
    )


def _load_base_model_and_tokenizer(config: TrainingConfig) -> tuple[Any, Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from skynet.config import resolve_local_model_path

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    model_source = resolve_local_model_path(config.base_model)

    tokenizer = AutoTokenizer.from_pretrained(model_source)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}

    if use_cuda and config.use_4bit:
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.bfloat16 if config.precision == "bf16" else torch.float16
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["device_map"] = "auto"
    else:
        if use_cuda:
            load_dtype = (
                torch.bfloat16
                if config.precision == "bf16"
                else torch.float16
                if config.precision == "fp16"
                else torch.float32
            )
            model_kwargs.update(transformers_dtype_kwargs(load_dtype))
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs.update(transformers_dtype_kwargs(torch.float32))

    model = AutoModelForCausalLM.from_pretrained(model_source, **model_kwargs)
    if not use_cuda:
        model.to(device)
    return model, tokenizer, device


def train_positivity_model(
    config: TrainingConfig,
    *,
    model_override: Any | None = None,
    tokenizer_override: Any | None = None,
    merge_base_model_override: Any | None = None,
) -> TrainingReport:
    """Run one complete Positivity corrective token-span LoRA training round.

    When ``config.merge_after_train`` is ``True``, automatically folds the LoRA adapter
    back into the base weights and asserts ``param_delta == 0``.
    """
    import torch
    from peft import LoraConfig as PeftLoraConfig
    from peft import get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import DataLoader

    _set_seed(config.seed)

    if model_override is not None and tokenizer_override is not None:
        model = model_override
        tokenizer = tokenizer_override
        device = next(model.parameters()).device
        use_cuda = device.type == "cuda"
    else:
        model, tokenizer, device = _load_base_model_and_tokenizer(config)
        use_cuda = device.type == "cuda"

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    records, ds_report = filter_and_mix_records(
        config.train_files,
        replay_files=config.replay_files,
        replay_ratio=config.replay_ratio,
        filter_config=config.filters,
        tokenizer=tokenizer,
        seed=config.seed,
    )
    if not records:
        raise ValueError(
            f"No valid training examples left after AntiBloatFilter "
            f"(loaded={ds_report.total_loaded}, rejected={ds_report.rejected})."
        )

    sequences, total_target, total_corrected, total_anchor = tokenize_records(
        records,
        tokenizer,
        max_seq_len=config.max_seq_len,
        loss_config=config.positivity,
    )

    base_param_count = count_model_parameters(model)

    if use_cuda and config.use_4bit and model_override is None:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=config.gradient_checkpointing
        )
    elif config.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    targets = _select_lora_targets(model, config.lora.target_modules)
    peft_cfg = PeftLoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.lora_alpha,
        lora_dropout=config.lora.lora_dropout,
        target_modules=targets,
        bias=config.lora.bias,
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, peft_cfg)
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)

    dataset = PositivityDataset(sequences)
    collator = PositivityDataCollator(pad_token_id=int(tokenizer.pad_token_id))
    generator = torch.Generator().manual_seed(config.seed)
    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collator,
        generator=generator,
    )

    optimizer = torch.optim.AdamW(
        (p for p in peft_model.parameters() if p.requires_grad),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    steps_per_epoch = max(1, math.ceil(len(dataloader) / config.grad_accum_steps))
    total_opt_steps = steps_per_epoch * config.epochs
    warmup_steps = int(total_opt_steps * config.warmup_ratio)

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    correction_threshold = (
        0.5 * (config.positivity.correction_weight + config.positivity.anchor_weight)
        if config.positivity.correction_weight > config.positivity.anchor_weight
        else 0.5 * config.positivity.correction_weight
    )

    amp_enabled = use_cuda and config.precision in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if config.precision == "bf16" else torch.float16
    use_scaler = use_cuda and config.precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None

    peft_model.train()
    initial_loss: float | None = None
    final_loss = 0.0
    final_corr_nll = 0.0
    final_anch_nll = 0.0
    opt_steps = 0

    for _epoch in range(config.epochs):
        optimizer.zero_grad(set_to_none=True)
        for batch_idx, batch in enumerate(dataloader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            token_weights = batch["token_weights"].to(device)

            with torch.amp.autocast(
                device_type="cuda" if use_cuda else "cpu",
                dtype=amp_dtype,
                enabled=amp_enabled,
            ):
                outputs = peft_model(input_ids=input_ids, attention_mask=attention_mask)
                loss_out = compute_positivity_span_loss(
                    outputs.logits,
                    labels,
                    token_weights,
                    correction_threshold=correction_threshold,
                    label_smoothing=config.positivity.label_smoothing,
                )
                scaled_loss = loss_out.loss / config.grad_accum_steps

            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            step_loss = float(loss_out.loss.detach().item())
            if initial_loss is None:
                initial_loss = step_loss
            final_loss = step_loss
            final_corr_nll = loss_out.mean_nll_corrected
            final_anch_nll = loss_out.mean_nll_anchor

            is_update_step = (batch_idx % config.grad_accum_steps == 0) or (
                batch_idx == len(dataloader)
            )
            if is_update_step:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(peft_model.parameters(), config.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(peft_model.parameters(), config.max_grad_norm)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_steps += 1

    adapter_out = Path(config.output_dir)
    adapter_out.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(adapter_out))
    tokenizer.save_pretrained(str(adapter_out))

    merge_report_dict: dict[str, Any] | None = None
    merged_dir_str: str | None = None
    if config.merge_after_train:
        # Release quantized/training model and optimizer states before clean full-precision merge.
        del peft_model
        del optimizer
        del scheduler
        if model_override is None:
            del model
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

        merge_rep: MergeReport = merge_lora_without_bloat(
            base_model=config.base_model,
            adapter_path=adapter_out,
            output_dir=config.merged_output_dir,
            precision=config.precision,
            max_disk_growth_ratio=config.max_disk_growth_ratio,
            base_model_override=merge_base_model_override,
            tokenizer_override=tokenizer_override,
        )
        merge_report_dict = asdict(merge_rep)
        merged_dir_str = str(config.merged_output_dir)

    report = TrainingReport(
        base_model=config.base_model,
        adapter_output_dir=str(adapter_out),
        merged_output_dir=merged_dir_str,
        device=str(device),
        epochs=config.epochs,
        optimizer_steps=opt_steps,
        accepted_examples=ds_report.accepted,
        rejected_examples=ds_report.rejected,
        corrective_examples=ds_report.corrective_examples,
        pure_positive_examples=ds_report.pure_positive_examples,
        replay_examples=ds_report.replay_examples,
        total_target_tokens=total_target,
        total_corrected_tokens=total_corrected,
        total_anchor_tokens=total_anchor,
        initial_loss=float(initial_loss if initial_loss is not None else 0.0),
        final_loss=final_loss,
        final_corrected_span_nll=final_corr_nll,
        final_anchor_span_nll=final_anch_nll,
        base_param_count=base_param_count,
        trainable_lora_params=int(trainable_params),
        merge_report=merge_report_dict,
    )
    (adapter_out / "positivity_training_report.json").write_text(
        json.dumps(asdict(report), indent=2), encoding="utf-8"
    )
    return report
