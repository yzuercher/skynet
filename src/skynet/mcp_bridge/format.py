"""Compact, anti-sycophancy prompt and `<tool_call>` serialization for Windows-MCP."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from skynet.mcp_bridge.schemas import compact_tool_catalog

TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

DEFAULT_SYSTEM_PROMPT = (
    "You are Skynet, a precise Windows computer-use agent connected to Windows-MCP.\n"
    "Rules:\n"
    "1. Never use filler, flattery, apologies, or human-pleasing phrases.\n"
    "2. Prefer non-GUI tools (PowerShell, FileSystem, Process, Registry, Clipboard) over GUI clicks.\n"
    "3. When calling a tool, output ONLY <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call> "
    "with zero surrounding text.\n"
    "4. State facts, outcomes, or concrete blockers concisely. Never invent observations.\n"
    "5. Release desktop control with ControlStatus(release=true) when GUI work finishes.\n"
    "6. Ask concise confirmation before destructive commands (delete, kill, registry write/delete)."
)


@dataclass(frozen=True)
class ParsedToolCall:
    """Structured representation of a parsed `<tool_call>` block."""

    name: str
    arguments: dict[str, Any]
    raw_json: str


def build_system_prompt(include_tool_catalog: bool = True) -> str:
    """Build the compact anti-sycophancy system prompt with optional tool reference."""
    if not include_tool_catalog:
        return DEFAULT_SYSTEM_PROMPT
    return f"{DEFAULT_SYSTEM_PROMPT}\n\n{compact_tool_catalog()}"


def format_tool_call(name: str, arguments: dict[str, Any] | None = None) -> str:
    """Serialize a tool call into minimal, deterministic `<tool_call>` format."""
    payload = {"name": name, "arguments": arguments or {}}
    body = json.dumps(payload, ensure_ascii=False, separators=(", ", ": "))
    return f"{TOOL_CALL_OPEN}\n{body}\n{TOOL_CALL_CLOSE}"


def extract_tool_calls(text: str) -> tuple[list[ParsedToolCall], list[str]]:
    """Parse all `<tool_call>` blocks from assistant text.

    Returns ``(parsed_calls, parse_errors)``.
    """
    calls: list[ParsedToolCall] = []
    errors: list[str] = []

    for match in _TOOL_CALL_RE.finditer(text):
        raw_json = match.group(1)
        try:
            obj = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON inside <tool_call>: {exc}")
            continue

        if not isinstance(obj, dict):
            errors.append("<tool_call> payload must be a JSON object.")
            continue

        name = obj.get("name")
        arguments = obj.get("arguments", {})
        if not isinstance(name, str) or not name.strip():
            errors.append("<tool_call> missing non-empty string field 'name'.")
            continue
        if not isinstance(arguments, dict):
            errors.append(f"<tool_call> for '{name}' must have object field 'arguments'.")
            continue

        calls.append(ParsedToolCall(name=name, arguments=arguments, raw_json=raw_json))

    # Catch malformed / unclosed <tool_call> tags
    open_count = text.count(TOOL_CALL_OPEN)
    close_count = text.count(TOOL_CALL_CLOSE)
    if open_count != close_count or (open_count > 0 and len(calls) + len(errors) < open_count):
        errors.append("Malformed or unclosed <tool_call> tag detected.")

    return calls, errors


def strip_tool_calls(text: str) -> str:
    """Remove all `<tool_call>...</tool_call>` blocks and return remaining surrounding prose."""
    return _TOOL_CALL_RE.sub("", text).strip()
