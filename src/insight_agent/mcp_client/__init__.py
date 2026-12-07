"""Launch the fixed local service through the official SDK stdio transport."""

import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TextIO

from mcp import Client, StdioServerParameters, stdio_client

from insight_agent.mcp_server.contracts import DEFAULT_DATABASE, MAX_QUERY_SECONDS, MAX_TOOL_CALLS


@asynccontextmanager
async def open_client(
    database: Path = DEFAULT_DATABASE,
    *,
    query_timeout: float = MAX_QUERY_SECONDS,
    max_tool_calls: int = MAX_TOOL_CALLS,
    errlog: TextIO | None = None,
) -> AsyncIterator[Client]:
    parameters = StdioServerParameters(
        command=sys.executable,
        args=[
            "-I", "-m", "insight_agent.mcp_server",
            "--database", str(database.resolve()),
            "--query-timeout", str(query_timeout),
            "--max-tool-calls", str(max_tool_calls),
        ],
    )
    transport = parameters if errlog is None else stdio_client(parameters, errlog=errlog)
    async with Client(transport, read_timeout_seconds=10) as client:
        yield client
