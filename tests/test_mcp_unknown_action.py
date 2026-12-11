"""Unknown ``action`` values must surface as MCP tool errors (``isError=True``).

The consolidated dispatchers used to return ``{"error": ..., "valid_actions":
[...]}`` as an ordinary result, so MCP clients saw a *successful* call and had
no protocol-level signal that the request was rejected.
"""

from __future__ import annotations

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from crg.server import mcp

CONSOLIDATED_TOOLS = ["graph", "query", "review", "config", "security"]


@pytest.mark.parametrize("tool", CONSOLIDATED_TOOLS)
async def test_unknown_action_is_an_mcp_error_result(tool: str) -> None:
    async with Client(mcp) as client:
        result = await client.call_tool(
            tool, {"action": "__bogus__"}, raise_on_error=False
        )
    assert result.is_error is True
    text = "".join(getattr(block, "text", "") for block in result.content)
    assert "Unknown action '__bogus__'" in text
    assert "Valid actions:" in text


@pytest.mark.parametrize("tool", CONSOLIDATED_TOOLS)
async def test_unknown_action_raises_tool_error_by_default(tool: str) -> None:
    async with Client(mcp) as client:
        with pytest.raises(ToolError, match="Unknown action"):
            await client.call_tool(tool, {"action": "__bogus__"})


async def test_unknown_action_suggests_the_closest_valid_action() -> None:
    async with Client(mcp) as client:
        with pytest.raises(ToolError, match="Did you mean 'communities'"):
            await client.call_tool("query", {"action": "communitys"})
