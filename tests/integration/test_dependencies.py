import asyncio

import duckdb
from langgraph.graph import StateGraph
from mcp import Client
from mcp.server import MCPServer


def test_mcp_v2_in_memory_roundtrip():
    async def roundtrip():
        server = MCPServer("p0-sdk-check")

        @server.tool()
        def status() -> str:
            """Return a fixed test status."""
            return "ok"

        async with Client(server, raise_exceptions=True) as client:
            listing = await client.list_tools()
            assert [tool.name for tool in listing.tools] == ["status"]
            result = await client.call_tool("status", {})
            assert not result.is_error
            assert result.structured_content == {"result": "ok"}

    asyncio.run(asyncio.wait_for(roundtrip(), timeout=5))


def test_langgraph_stategraph_is_available():
    assert callable(StateGraph.compile)


def test_duckdb_executes_constant_in_memory():
    with duckdb.connect(":memory:", config={"threads": 1}) as connection:
        assert connection.execute("SELECT 42").fetchone() == (42,)
