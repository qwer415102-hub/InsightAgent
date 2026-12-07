import argparse
import logging
from pathlib import Path

from insight_agent.mcp_server.contracts import DEFAULT_DATABASE, MAX_QUERY_SECONDS, MAX_TOOL_CALLS
from insight_agent.mcp_server.server import create_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Start InsightAgent's local MCP stdio server.")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--query-timeout", type=float, default=MAX_QUERY_SECONDS)
    parser.add_argument("--max-tool-calls", type=int, default=MAX_TOOL_CALLS)
    args = parser.parse_args()
    if not args.database.is_file():
        parser.error("The synthetic database is missing. Run scripts/seed_database.py first.")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("mcp").setLevel(logging.CRITICAL)
    try:
        server = create_server(
            args.database.resolve(), query_timeout=args.query_timeout, max_tool_calls=args.max_tool_calls
        )
    except ValueError as error:
        parser.error(str(error))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
