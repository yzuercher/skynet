"""Exact CursorTouch/Windows-MCP tool registry (all 21 tools) and strict call validator.

Source of truth: https://github.com/CursorTouch/Windows-MCP (src/windows_mcp/tools/*.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolSchema:
    """Compact schema definition for a CursorTouch/Windows-MCP tool."""

    name: str
    summary: str
    allowed_params: frozenset[str]
    required_params: frozenset[str] = frozenset()
    enum_constraints: dict[str, frozenset[str]] = field(default_factory=dict)
    destructive: bool = False
    gui_tool: bool = False


WINDOWS_MCP_TOOLS: dict[str, ToolSchema] = {
    "Screenshot": ToolSchema(
        name="Screenshot",
        summary="Fast desktop or window screenshot without UI tree extraction.",
        allowed_params=frozenset(
            {
                "use_annotation",
                "width_reference_line",
                "height_reference_line",
                "display",
                "region",
                "window",
                "save_path",
            }
        ),
        gui_tool=True,
    ),
    "Snapshot": ToolSchema(
        name="Snapshot",
        summary="Desktop state with UI Automation element labels, window list, optional vision/OCR/DOM.",
        allowed_params=frozenset(
            {
                "use_vision",
                "use_dom",
                "use_annotation",
                "use_ui_tree",
                "width_reference_line",
                "height_reference_line",
                "display",
                "region",
                "window",
                "save_path",
                "max_tree_elements",
                "ocr",
                "ocr_language",
                "ocr_boxes",
            }
        ),
        gui_tool=True,
    ),
    "DisplayInventory": ToolSchema(
        name="DisplayInventory",
        summary="List monitor geometry, DPI, and display scale factors.",
        allowed_params=frozenset(),
        gui_tool=False,
    ),
    "App": ToolSchema(
        name="App",
        summary="Launch, switch, resize, minimize, maximize, or restore a Windows application.",
        allowed_params=frozenset(
            {"mode", "name", "window_loc", "window_size", "executable", "args", "cwd"}
        ),
        required_params=frozenset({"mode"}),
        enum_constraints={
            "mode": frozenset(
                {
                    "launch",
                    "launch_executable",
                    "resize",
                    "switch",
                    "minimize",
                    "maximize",
                    "restore",
                }
            )
        },
        gui_tool=True,
    ),
    "Click": ToolSchema(
        name="Click",
        summary="Click or hover at a UI element label or [x, y] coordinate.",
        allowed_params=frozenset({"loc", "label", "button", "clicks"}),
        enum_constraints={"button": frozenset({"left", "right", "middle"})},
        gui_tool=True,
    ),
    "Type": ToolSchema(
        name="Type",
        summary="Type text into a UI element by label or [x, y] coordinate.",
        allowed_params=frozenset(
            {"text", "loc", "label", "clear", "caret_position", "press_enter"}
        ),
        required_params=frozenset({"text"}),
        enum_constraints={"caret_position": frozenset({"start", "idle", "end"})},
        gui_tool=True,
    ),
    "Scroll": ToolSchema(
        name="Scroll",
        summary="Scroll horizontally or vertically at a target label or coordinate.",
        allowed_params=frozenset({"loc", "label", "type", "direction", "wheel_times"}),
        enum_constraints={
            "type": frozenset({"horizontal", "vertical"}),
            "direction": frozenset({"up", "down", "left", "right"}),
        },
        gui_tool=True,
    ),
    "Move": ToolSchema(
        name="Move",
        summary="Move mouse pointer or drag and drop between coordinates.",
        allowed_params=frozenset({"loc", "label", "drag", "from_loc", "duration"}),
        gui_tool=True,
    ),
    "Shortcut": ToolSchema(
        name="Shortcut",
        summary="Execute a keyboard shortcut combination (e.g. ctrl+c, alt+tab).",
        allowed_params=frozenset({"shortcut"}),
        required_params=frozenset({"shortcut"}),
        gui_tool=True,
    ),
    "MultiSelect": ToolSchema(
        name="MultiSelect",
        summary="Select multiple UI targets by labels or coordinates.",
        allowed_params=frozenset({"locs", "labels", "press_ctrl"}),
        gui_tool=True,
    ),
    "MultiEdit": ToolSchema(
        name="MultiEdit",
        summary="Fill multiple text fields in one call via labels or coordinates.",
        allowed_params=frozenset({"locs", "labels"}),
        destructive=True,
        gui_tool=True,
    ),
    "Wait": ToolSchema(
        name="Wait",
        summary="Pause execution for a non-negative duration in seconds.",
        allowed_params=frozenset({"duration"}),
        required_params=frozenset({"duration"}),
    ),
    "WaitFor": ToolSchema(
        name="WaitFor",
        summary="Block until a UI condition, text, or window appears or disappears.",
        allowed_params=frozenset(
            {"condition", "text", "window_name", "timeout", "interval", "use_dom"}
        ),
        required_params=frozenset({"condition"}),
        gui_tool=True,
    ),
    "Clipboard": ToolSchema(
        name="Clipboard",
        summary="Read or write Windows clipboard text.",
        allowed_params=frozenset({"mode", "text"}),
        required_params=frozenset({"mode"}),
        enum_constraints={"mode": frozenset({"get", "set"})},
    ),
    "Notification": ToolSchema(
        name="Notification",
        summary="Show a Windows toast notification (use sparingly).",
        allowed_params=frozenset({"title", "message", "app_id"}),
        required_params=frozenset({"title", "message"}),
    ),
    "PowerShell": ToolSchema(
        name="PowerShell",
        summary="Execute PowerShell commands or manage background shell jobs.",
        allowed_params=frozenset(
            {"command", "timeout", "max_output", "background", "job_id", "offset", "kill"}
        ),
        destructive=True,
    ),
    "FileSystem": ToolSchema(
        name="FileSystem",
        summary="Deterministic file operations: read, write, copy, move, delete, recycle, list, search, info.",
        allowed_params=frozenset(
            {
                "mode",
                "path",
                "destination",
                "content",
                "pattern",
                "recursive",
                "append",
                "overwrite",
                "offset",
                "limit",
                "encoding",
                "show_hidden",
                "max_output",
            }
        ),
        required_params=frozenset({"mode", "path"}),
        enum_constraints={
            "mode": frozenset(
                {"read", "write", "copy", "move", "delete", "recycle", "list", "search", "info"}
            )
        },
        destructive=True,
    ),
    "Registry": ToolSchema(
        name="Registry",
        summary="Read, list, set, or delete Windows Registry keys and values.",
        allowed_params=frozenset({"mode", "path", "name", "value", "type", "max_output"}),
        required_params=frozenset({"mode", "path"}),
        enum_constraints={"mode": frozenset({"get", "set", "delete", "list"})},
        destructive=True,
    ),
    "Process": ToolSchema(
        name="Process",
        summary="List running processes or terminate a process by PID or name.",
        allowed_params=frozenset({"mode", "name", "pid", "sort_by", "limit", "force"}),
        required_params=frozenset({"mode"}),
        enum_constraints={
            "mode": frozenset({"list", "kill"}),
            "sort_by": frozenset({"memory", "cpu", "name"}),
        },
        destructive=True,
    ),
    "Scrape": ToolSchema(
        name="Scrape",
        summary="Fetch a URL as cleaned text or inspect the active browser tab DOM.",
        allowed_params=frozenset({"url", "query", "use_dom", "use_sampling"}),
        required_params=frozenset({"url"}),
    ),
    "ControlStatus": ToolSchema(
        name="ControlStatus",
        summary="Inspect desktop control ownership or release AI control back to the user.",
        allowed_params=frozenset({"release"}),
    ),
}


@dataclass(frozen=True)
class ToolValidationResult:
    """Validation outcome for a single Windows-MCP tool call."""

    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_tool_call(name: str, arguments: dict[str, Any]) -> ToolValidationResult:
    """Validate a tool call against the CursorTouch/Windows-MCP schema."""
    errors: list[str] = []
    warnings: list[str] = []

    schema = WINDOWS_MCP_TOOLS.get(name)
    if schema is None:
        return ToolValidationResult(
            valid=False,
            errors=[f"Unknown Windows-MCP tool '{name}'."],
        )

    if not isinstance(arguments, dict):
        return ToolValidationResult(
            valid=False,
            errors=[f"Arguments for '{name}' must be a JSON object."],
        )

    arg_keys = set(arguments.keys())
    unknown = sorted(arg_keys - schema.allowed_params)
    if unknown:
        errors.append(f"Tool '{name}' received unknown parameter(s): {', '.join(unknown)}.")

    missing = sorted(schema.required_params - arg_keys)
    if missing:
        errors.append(f"Tool '{name}' missing required parameter(s): {', '.join(missing)}.")

    for param, allowed_vals in schema.enum_constraints.items():
        if param in arguments and arguments[param] is not None:
            val = arguments[param]
            if val not in allowed_vals:
                errors.append(
                    f"Tool '{name}' parameter '{param}' got '{val}'; "
                    f"expected one of {sorted(allowed_vals)}."
                )

    # Tool-specific semantic checks from CursorTouch/Windows-MCP
    if name == "Click" and "loc" not in arguments and "label" not in arguments:
        errors.append("Tool 'Click' requires either 'loc' or 'label'.")

    if name == "Wait":
        dur = arguments.get("duration")
        if isinstance(dur, (int, float)) and dur < 0:
            errors.append("Tool 'Wait' requires duration >= 0.")

    if name == "Clipboard" and arguments.get("mode") == "set" and not arguments.get("text"):
        errors.append("Tool 'Clipboard' with mode='set' requires non-empty 'text'.")

    if name == "FileSystem":
        mode = arguments.get("mode")
        if mode in ("copy", "move") and not arguments.get("destination"):
            errors.append(f"Tool 'FileSystem' with mode='{mode}' requires 'destination'.")
        if mode == "write" and "content" not in arguments:
            errors.append("Tool 'FileSystem' with mode='write' requires 'content'.")

    if name == "App":
        mode = arguments.get("mode")
        if mode == "launch_executable" and not arguments.get("executable"):
            errors.append("Tool 'App' with mode='launch_executable' requires 'executable'.")
        if mode in ("launch", "switch", "resize", "minimize", "maximize", "restore"):
            if not arguments.get("name"):
                errors.append(f"Tool 'App' with mode='{mode}' requires 'name'.")

    if name == "Snapshot":
        if arguments.get("window") is not None and any(
            arguments.get(k) is not None for k in ("display", "region")
        ):
            errors.append("Tool 'Snapshot' cannot combine 'window' with 'display' or 'region'.")

    if name == "Screenshot":
        if arguments.get("window") is not None and any(
            arguments.get(k) is not None for k in ("display", "region")
        ):
            errors.append("Tool 'Screenshot' cannot combine 'window' with 'display' or 'region'.")

    if name == "Registry" and arguments.get("mode") == "delete" and not arguments.get("name"):
        warnings.append(
            "Tool 'Registry' delete without 'name' removes an entire key; verify path is not a root hive."
        )

    return ToolValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)


def compact_tool_catalog() -> str:
    """Render a compact, token-efficient summary of all 21 Windows-MCP tools for the system prompt."""
    lines = ["Windows-MCP tools (prefer non-GUI tools over GUI when equivalent):"]
    for name, schema in WINDOWS_MCP_TOOLS.items():
        params = ", ".join(sorted(schema.allowed_params))
        lines.append(f"- {name}({params}): {schema.summary}")
    return "\n".join(lines)
