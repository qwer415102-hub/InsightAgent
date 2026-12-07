import asyncio
from pathlib import Path

from mcp import Client

from insight_agent.mcp_client import open_client


class TaskSession:
    """Own a lazy stdio session in one task while LangGraph nodes use the client."""

    def __init__(self, database: Path, query_timeout: float):
        self.database = database
        self.query_timeout = query_timeout
        self.error = "database_unavailable"
        self._owner: asyncio.Task | None = None
        self._client: asyncio.Future[Client | None] | None = None
        self._stop = asyncio.Event()

    async def get(self) -> Client | None:
        if self._client is None:
            if not self.database.is_file():
                return None
            self._client = asyncio.get_running_loop().create_future()
            self._owner = asyncio.create_task(self._serve(self._client))
        return await asyncio.shield(self._client)

    async def _serve(self, ready: asyncio.Future[Client | None]) -> None:
        try:
            async with open_client(self.database, query_timeout=self.query_timeout) as client:
                ready.set_result(client)
                await self._stop.wait()
        except Exception:
            self.error = "tool_transport"
            if not ready.done():
                ready.set_result(None)

    async def close(self) -> None:
        if self._owner is not None:
            if not self._client.done():
                self._owner.cancel()
            self._stop.set()
            await asyncio.gather(self._owner, return_exceptions=True)
