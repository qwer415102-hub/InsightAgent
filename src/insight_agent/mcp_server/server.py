import asyncio
import json
import logging
from collections import OrderedDict
from pathlib import Path
from time import perf_counter
from typing import Annotated
from uuid import uuid4

from mcp.server import MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel, Field, TypeAdapter

from insight_agent.analytics.contracts import (
    ChartRequest, ChartResult, ChartType, ColumnName, Operation, QueryId,
    StatisticRequest, StatisticsResult, TopK,
)
from insight_agent.analytics.operations import compute_statistics as summarize, create_chart_spec as plot
from insight_agent.database.catalog import MetricDefinition, get_catalog
from insight_agent.database.schema import TABLES, Dataset, Table
from insight_agent.mcp_server.contracts import (
    DEFAULT_MAX_ROWS,
    ERROR_MESSAGES,
    MAX_QUERY_SECONDS,
    MAX_TOOL_CALLS,
    BusinessName,
    QueryFailure,
    QueryResponse,
    QueryRows,
    RowLimit,
    SQLText,
)
from insight_agent.mcp_server.runner import run_query

_LOG = logging.getLogger(__name__)
_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)
_TABLE = TypeAdapter(Table)
_MAX_CACHED_QUERIES = 8


class TableSummary(BaseModel):
    name: str
    description: str


class TableList(BaseModel):
    dataset: Dataset
    tables: tuple[TableSummary, ...]


def _success(value: BaseModel | Table) -> CallToolResult:
    payload = value.model_dump(mode="json") if isinstance(value, BaseModel) else _TABLE.dump_python(
        value, mode="json"
    )
    return CallToolResult(
        structured_content=payload,
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
    )


def _failure(code: str, request_id: str, detail: str | None = None) -> CallToolResult:
    return CallToolResult(
        is_error=True,
        meta={"code": code, "request_id": request_id, **({"detail": detail} if detail else {})},
        content=[TextContent(type="text", text=f"{code}: {ERROR_MESSAGES[code]}")],
    )


def _observe_completion(task: asyncio.Task[QueryRows]) -> None:
    # A cancelled MCP request can leave a still-running worker. Collect its exception if it fails.
    if not task.cancelled():
        task.exception()


def create_server(
    database: Path, *, query_timeout: float = MAX_QUERY_SECONDS, max_tool_calls: int = MAX_TOOL_CALLS
) -> MCPServer:
    if not 0 < query_timeout <= MAX_QUERY_SECONDS:
        raise ValueError("Query deadline must be within (0, 5] seconds.")
    if not 1 <= max_tool_calls <= MAX_TOOL_CALLS:
        raise ValueError("Tool call budget must be within [1, 64].")

    catalog = get_catalog()
    metric_by_name = {metric.name: metric for metric in catalog.metrics}
    table_list = TableList(
        dataset=catalog.dataset,
        tables=tuple(TableSummary(name=table.name, description=table.description) for table in catalog.tables),
    )
    remaining = max_tool_calls
    running: asyncio.Task[QueryRows] | None = None
    results: OrderedDict[str, QueryResponse] = OrderedDict()
    server = MCPServer("insight-agent")

    def reserve() -> bool:
        nonlocal remaining
        if remaining == 0:
            return False
        remaining -= 1
        return True

    @server.tool(annotations=_READ_ONLY)
    async def list_tables() -> Annotated[CallToolResult, TableList]:
        """List the allowed business tables and synthetic dataset metadata."""
        if not reserve():
            return _failure("tool_budget", str(uuid4()))
        return _success(table_list)

    @server.tool(annotations=_READ_ONLY)
    async def describe_table(table_name: BusinessName) -> Annotated[CallToolResult, Table]:
        """Describe column types and keys for a business table."""
        if not reserve():
            return _failure("tool_budget", str(uuid4()))
        table = TABLES.get(table_name)
        if table is None:
            return _failure("unknown_table", str(uuid4()))
        return _success(table)

    @server.tool(annotations=_READ_ONLY)
    async def get_metric_definition(metric_name: BusinessName) -> Annotated[CallToolResult, MetricDefinition]:
        """Return the fixed business definition of a named metric."""
        if not reserve():
            return _failure("tool_budget", str(uuid4()))
        metric = metric_by_name.get(metric_name)
        if metric is None:
            return _failure("unknown_metric", str(uuid4()))
        return _success(metric)

    @server.tool(annotations=_READ_ONLY)
    async def execute_readonly_sql(
        sql: SQLText, max_rows: RowLimit = DEFAULT_MAX_ROWS
    ) -> Annotated[CallToolResult, QueryResponse]:
        """Run one allowed DuckDB SELECT using the synthetic dataset. Rows are bounded."""
        nonlocal running
        request_id = str(uuid4())
        started = perf_counter()
        tables: tuple[str, ...] = ()
        try:
            if not reserve():
                raise QueryFailure("tool_budget")
            if running is not None and not running.done():
                raise QueryFailure("query_busy")
            running = asyncio.create_task(asyncio.to_thread(run_query, database, sql, max_rows, query_timeout))
            running.add_done_callback(_observe_completion)
            data = await asyncio.shield(running)
            tables = data.tables
            code = "ok"
            query_result = QueryResponse(query_id=request_id, **data.model_dump())
            result = _success(query_result)
            results[request_id] = query_result
            if len(results) > _MAX_CACHED_QUERIES:
                results.popitem(last=False)
        except QueryFailure as error:
            code = error.code
            result = _failure(code, request_id, error.detail)
        _LOG.info(json.dumps({
            "event": "sql_tool",
            "request_id": request_id,
            "status": code,
            "tables": tables,
            "elapsed_ms": round((perf_counter() - started) * 1000, 3),
        }))
        return result

    def cached_query(query_id: str) -> QueryResponse:
        if not reserve():
            raise QueryFailure("tool_budget")
        if query_id not in results:
            raise QueryFailure("unknown_query")
        return results[query_id]

    @server.tool(annotations=_READ_ONLY)
    async def compute_statistics(
        query_id: QueryId, operation: Operation, columns: Annotated[list[ColumnName], Field(min_length=1, max_length=2)],
        k: TopK = 5,
    ) -> Annotated[CallToolResult, StatisticsResult]:
        """Compute a fixed statistic on a complete result from this session."""
        try:
            query = cached_query(query_id)
            return _success(summarize(query, StatisticRequest(operation=operation, columns=columns, k=k)))
        except QueryFailure as error:
            return _failure(error.code, str(uuid4()))

    @server.tool(annotations=_READ_ONLY)
    async def create_chart_spec(
        query_id: QueryId, chart_type: ChartType, x: ColumnName, y: ColumnName,
    ) -> Annotated[CallToolResult, ChartResult]:
        """Build a Plotly spec using two columns from a complete result in this session."""
        try:
            query = cached_query(query_id)
            return _success(plot(query, ChartRequest(chart_type=chart_type, x=x, y=y)))
        except QueryFailure as error:
            return _failure(error.code, str(uuid4()))

    return server
