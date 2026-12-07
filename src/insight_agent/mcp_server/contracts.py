import re
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field

from insight_agent.database.schema import DATASET
from insight_agent.database.sql_policy import MAX_SQL_BYTES

DEFAULT_DATABASE = Path("data") / "local" / f"{DATASET.dataset_version}.duckdb"
DEFAULT_MAX_ROWS = 100
MAX_ROWS = 1000
MAX_TOOL_CALLS = 64
MAX_QUERY_SECONDS = 5.0
MAX_COLUMNS = 32
MAX_CELL_BYTES = 4096
MAX_RESULT_BYTES = 256 * 1024

SQLText = Annotated[str, Field(strict=True, min_length=1, max_length=MAX_SQL_BYTES)]
RowLimit = Annotated[int, Field(strict=True, ge=1, le=MAX_ROWS)]
BusinessName = Annotated[str, Field(strict=True, min_length=1, max_length=64)]
Cell = str | int | float | bool | None

ERROR_MESSAGES = {
    "unknown_table": "Unknown business table.",
    "unknown_metric": "Unknown business metric.",
    "invalid_sql": "Provide exactly one valid DuckDB SELECT statement.",
    "denied_sql": "SQL contains a table, function, or operation outside the read-only policy.",
    "query_too_complex": "SQL exceeds the supported query complexity or join rules.",
    "query_error": "The approved query could not be evaluated. Check column names and SQL types.",
    "query_resource_limit": "The query exceeded a database resource limit.",
    "query_permission": "The database denied an operation.",
    "query_timeout": "The query worker exceeded its time limit.",
    "query_busy": "A query is already running in this server.",
    "result_limit": "The result exceeds supported cell or column limits.",
    "tool_budget": "This server has reached its tool call limit.",
    "database_unavailable": "The configured synthetic database could not be opened or verified.",
    "worker_error": "The query worker failed.",
    "unknown_query": "The approved query ID is unavailable in this session.",
    "invalid_analysis_columns": "The requested columns do not match the analysis operation.",
    "insufficient_evidence": "The query result does not contain complete usable evidence.",
    "analysis_limit": "The query result is too large for this analysis.",
    "chart_precision": "A chart point would lose numeric precision.",
}


def safe_query_detail(value: object) -> str | None:
    if not isinstance(value, str) or not value.startswith((
        "Binder Error:", "Conversion Error:", "Parser Error:", "Invalid Input Error:",
        "Catalog Error:", "Out of Range Error:", "Type Mismatch Error:",
    )):
        return None
    if re.search(r"(?i)[a-z]:[\\/]|\\\\|\b(?:https?|file|s3)://|(?<!\w)/(?:[\w.-]+/)+", value):
        return None
    return value[:1600]


class QueryFailure(Exception):
    def __init__(self, code: str, detail: object = None):
        super().__init__(ERROR_MESSAGES[code])
        self.code = code
        self.detail = safe_query_detail(detail) if code == "query_error" else None


class QueryRows(BaseModel, extra="forbid"):
    columns: list[str]
    column_types: list[str]
    rows: list[list[Cell]]
    row_count: int
    truncated: bool
    tables: tuple[str, ...]
    execution_ms: float


class QueryResponse(QueryRows):
    query_id: str
