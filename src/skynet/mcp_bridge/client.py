"""Async client bridge to CursorTouch/Windows-MCP (stdio or streamable-http) plus test mock."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from skynet.mcp_bridge.schemas import WINDOWS_MCP_TOOLS, validate_tool_call


@dataclass(frozen=True)
class MCPCallResult:
    """Normalized response from a Windows-MCP tool invocation."""

    ok: bool
    output: str
    error: str | None = None


class WindowsMCPClientProtocol(Protocol):
    """Protocol shared by live Windows-MCP clients and offline mocks."""

    async def list_tools(self) -> list[str]: ...
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> MCPCallResult: ...


class StdioWindowsMCPClient:
    """Connects directly to `CursorTouch/Windows-MCP` over stdio (`uvx windows-mcp serve`)."""

    def __init__(
        self,
        command: str = "uvx",
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.command = command
        self.args = args if args is not None else ["windows-mcp", "serve"]
        self.env = env
        self._exit_stack: Any = None
        self._session: Any = None

    async def __aenter__(self) -> "StdioWindowsMCPClient":
        from contextlib import AsyncExitStack

        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        self._exit_stack = AsyncExitStack()
        params = StdioServerParameters(command=self.command, args=self.args, env=self.env)
        read_stream, write_stream = await self._exit_stack.enter_async_context(stdio_client(params))
        self._session = await self._exit_stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )
        await self._session.initialize()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
            self._exit_stack = None
            self._session = None

    async def list_tools(self) -> list[str]:
        if self._session is None:
            raise RuntimeError("StdioWindowsMCPClient must be used inside `async with`.")
        response = await self._session.list_tools()
        return [tool.name for tool in response.tools]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> MCPCallResult:
        if self._session is None:
            raise RuntimeError("StdioWindowsMCPClient must be used inside `async with`.")
        validation = validate_tool_call(name, arguments)
        if not validation.valid:
            return MCPCallResult(ok=False, output="", error="; ".join(validation.errors))

        try:
            result = await self._session.call_tool(name, arguments=arguments)
        except Exception as exc:
            return MCPCallResult(ok=False, output="", error=str(exc))

        text_parts: list[str] = []
        for item in getattr(result, "content", []) or []:
            text = getattr(item, "text", None)
            if text is not None:
                text_parts.append(str(text))
            elif getattr(item, "type", None) == "image":
                text_parts.append("[image captured]")
            else:
                text_parts.append(str(item))

        joined = "\n".join(text_parts).strip()
        is_error = bool(getattr(result, "isError", False))
        return MCPCallResult(
            ok=not is_error,
            output="" if is_error else joined,
            error=joined if is_error else None,
        )


class MockWindowsMCPClient:
    """Deterministic offline mock of CursorTouch/Windows-MCP for Linux/CI testing."""

    def __init__(self, handlers: dict[str, Any] | None = None) -> None:
        self.handlers = handlers or {}
        self.call_history: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> list[str]:
        return sorted(WINDOWS_MCP_TOOLS.keys())

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> MCPCallResult:
        self.call_history.append((name, dict(arguments)))
        validation = validate_tool_call(name, arguments)
        if not validation.valid:
            return MCPCallResult(ok=False, output="", error="; ".join(validation.errors))

        handler = self.handlers.get(name)
        if callable(handler):
            res = handler(arguments)
            if isinstance(res, MCPCallResult):
                return res
            return MCPCallResult(ok=True, output=str(res))

        return MCPCallResult(ok=True, output=f"[mock {name} ok] args={arguments}")
