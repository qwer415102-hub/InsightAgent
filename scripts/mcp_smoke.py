import argparse
import asyncio
import json
from pathlib import Path

from mcp.types import CallToolResult

from insight_agent.mcp_client import open_client
from insight_agent.mcp_server.contracts import DEFAULT_DATABASE


def _payload(result: CallToolResult) -> dict:
    if result.is_error or result.structured_content is None:
        raise RuntimeError("Expected a successful structured MCP tool result.")
    return result.structured_content


async def smoke(database: Path) -> None:
    async with open_client(database) as client:
        listing = await client.list_tools()
        names = sorted(tool.name for tool in listing.tools)
        catalog = _payload(await client.call_tool("list_tables", {}))
        table = _payload(await client.call_tool("describe_table", {"table_name": "refunds"}))
        metric = _payload(await client.call_tool("get_metric_definition", {"metric_name": "net_sales"}))
        query = _payload(await client.call_tool("execute_readonly_sql", {
            "sql": "SELECT COUNT(*) AS completed_orders FROM orders WHERE status = 'completed'"
        }))
        denied = await client.call_tool("execute_readonly_sql", {"sql": "SELECT * FROM dataset_metadata"})
        if not denied.is_error or not denied.meta or denied.meta.get("code") != "denied_sql":
            raise RuntimeError("Expected the server to protect the internal metadata table.")
        print(json.dumps({
            "tools": names,
            "dataset": catalog["dataset"]["dataset_version"],
            "described_table": table["name"],
            "metric": metric["name"],
            "columns": query["columns"],
            "rows": query["rows"],
            "truncated": query["truncated"],
            "denied_code": denied.meta["code"],
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exercise the real InsightAgent MCP stdio service.")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    asyncio.run(smoke(parser.parse_args().database))
