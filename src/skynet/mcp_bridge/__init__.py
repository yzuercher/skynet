"""Bridge to CursorTouch/Windows-MCP tool schemas, formatting, and live MCP execution."""

from skynet.mcp_bridge.format import (
    DEFAULT_SYSTEM_PROMPT,
    ParsedToolCall,
    build_system_prompt,
    extract_tool_calls,
    format_tool_call,
    strip_tool_calls,
)
from skynet.mcp_bridge.schemas import (
    WINDOWS_MCP_TOOLS,
    ToolSchema,
    ToolValidationResult,
    validate_tool_call,
)

__all__ = [
    "DEFAULT_SYSTEM_PROMPT",
    "ParsedToolCall",
    "ToolSchema",
    "ToolValidationResult",
    "WINDOWS_MCP_TOOLS",
    "build_system_prompt",
    "extract_tool_calls",
    "format_tool_call",
    "strip_tool_calls",
    "validate_tool_call",
]
