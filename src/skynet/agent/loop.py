"""Agent execution loop running a local Skynet model against CursorTouch/Windows-MCP.

Every step is logged as a TrajectoryStep so imperfect tool calls or verbose outputs can
be corrected directly via `skynet correct` and folded back into the model in the next
Positivity training round.
"""

from __future__ import annotations

import json
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Protocol, Sequence

from skynet.correction.store import ChatMessage, TrajectoryRecord, TrajectoryStep
from skynet.mcp_bridge.client import WindowsMCPClientProtocol
from skynet.mcp_bridge.format import build_system_prompt, extract_tool_calls
from skynet.positivity.dataset import render_prompt


class ModelBackend(Protocol):
    """Minimal synchronous generation interface for local checkpoints or servers."""

    model_name: str

    def generate(self, messages: Sequence[ChatMessage], *, max_new_tokens: int = 256) -> str: ...


class TransformersBackend:
    """Runs a local HuggingFace/merged Skynet checkpoint on CUDA or CPU."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        precision: str = "bf16",
        temperature: float = 0.0,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from skynet.config import resolve_local_model_path, transformers_dtype_kwargs

        self.model_name = resolve_local_model_path(model_path)
        self.temperature = temperature
        use_cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if use_cuda else "cpu")

        dtype = (
            torch.bfloat16
            if use_cuda and precision == "bf16"
            else torch.float16
            if use_cuda and precision == "fp16"
            else torch.float32
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            device_map="auto" if use_cuda else None,
            low_cpu_mem_usage=True,
            **transformers_dtype_kwargs(dtype),
        )
        if not use_cuda:
            self.model.to(self.device)
        self.model.eval()

    def close(self) -> None:
        """Release model weights and CUDA cache so another checkpoint can be loaded safely."""
        import gc

        import torch

        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "tokenizer"):
            del self.tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def generate(self, messages: Sequence[ChatMessage], *, max_new_tokens: int = 256) -> str:
        import torch

        prompt = render_prompt(messages, tokenizer=self.tokenizer)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        prompt_len = inputs["input_ids"].shape[1]

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "do_sample": self.temperature > 0.0,
        }
        if self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        new_tokens = output_ids[0, prompt_len:]
        return str(self.tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()


class OpenAICompatibleBackend:
    """Connects to any local OpenAI-compatible server (llama.cpp, vLLM, Ollama, LM Studio)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        model_name: str = "skynet",
        api_key: str = "local",
        temperature: float = 0.0,
        timeout_sec: int = 120,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.temperature = temperature
        self.timeout_sec = timeout_sec

    def close(self) -> None:
        """No-op for symmetry with TransformersBackend."""

    def generate(self, messages: Sequence[ChatMessage], *, max_new_tokens: int = 256) -> str:
        api_messages: list[dict[str, str]] = []
        if not any(m.role == "system" for m in messages):
            api_messages.append({"role": "system", "content": build_system_prompt()})
        for m in messages:
            api_messages.append(
                {
                    "role": "user" if m.role == "tool" else m.role,
                    "content": (
                        f"<tool_response>\n{m.content}\n</tool_response>"
                        if m.role == "tool"
                        else m.content
                    ),
                }
            )
        payload = {
            "model": self.model_name,
            "messages": api_messages,
            "max_tokens": max_new_tokens,
            "temperature": self.temperature,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"]).strip()


async def run_agent_episode(
    task: str,
    backend: ModelBackend,
    mcp_client: WindowsMCPClientProtocol,
    *,
    max_steps: int = 8,
    max_new_tokens: int = 256,
    trajectory_log_path: str | Path | None = "data/trajectories/runs.jsonl",
    include_tool_catalog: bool = True,
) -> TrajectoryRecord:
    """Execute a multi-step task via Windows-MCP and record the full trajectory."""
    messages: list[ChatMessage] = [
        ChatMessage(role="system", content=build_system_prompt(include_tool_catalog)),
        ChatMessage(role="user", content=task.strip()),
    ]
    steps: list[TrajectoryStep] = []
    succeeded: bool | None = None

    for step_idx in range(max_steps):
        prompt_snapshot = list(messages)
        output = backend.generate(prompt_snapshot, max_new_tokens=max_new_tokens)
        calls, parse_errors = extract_tool_calls(output)

        if parse_errors:
            err_msg = "; ".join(parse_errors)
            steps.append(
                TrajectoryStep(
                    step_index=step_idx,
                    prompt_messages=prompt_snapshot,
                    model_output=output,
                    tool_error=err_msg,
                )
            )
            messages.append(ChatMessage(role="assistant", content=output))
            messages.append(ChatMessage(role="tool", content=f"ERROR: {err_msg}"))
            continue

        if not calls:
            steps.append(
                TrajectoryStep(
                    step_index=step_idx,
                    prompt_messages=prompt_snapshot,
                    model_output=output,
                )
            )
            succeeded = True
            break

        # Execute the first tool call deterministically (one action per observation turn)
        call = calls[0]
        result = await mcp_client.call_tool(call.name, call.arguments)
        steps.append(
            TrajectoryStep(
                step_index=step_idx,
                prompt_messages=prompt_snapshot,
                model_output=output,
                tool_name=call.name,
                tool_arguments=call.arguments,
                tool_result=result.output if result.ok else None,
                tool_error=result.error,
            )
        )
        messages.append(ChatMessage(role="assistant", content=output))
        obs_text = result.output if result.ok else f"ERROR: {result.error}"
        messages.append(ChatMessage(role="tool", content=obs_text))

    record = TrajectoryRecord(
        run_id=f"run-{uuid.uuid4().hex[:10]}",
        task=task.strip(),
        model=backend.model_name,
        steps=steps,
        succeeded=succeeded,
    )

    if trajectory_log_path is not None:
        out = Path(trajectory_log_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")

    return record
