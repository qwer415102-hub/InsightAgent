import json
import math
import sys
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from time import perf_counter

import duckdb

from insight_agent.database.connection import open_readonly_database
from insight_agent.database.schema import DATASET
from insight_agent.database.sql_policy import PolicyError, validate_query
from insight_agent.mcp_server.contracts import (
    MAX_CELL_BYTES,
    MAX_COLUMNS,
    MAX_RESULT_BYTES,
    MAX_ROWS,
    Cell,
    QueryFailure,
    QueryRows,
)


def _encode_cell(value: object) -> Cell:
    if isinstance(value, (date, datetime)):
        value = value.isoformat()
    elif isinstance(value, Decimal):
        value = str(value)
    if isinstance(value, str):
        if len(value.encode("utf-8")) > MAX_CELL_BYTES:
            raise QueryFailure("result_limit")
    elif isinstance(value, float) and not math.isfinite(value):
        raise QueryFailure("result_limit")
    elif value is not None and not isinstance(value, (int, float, bool)):
        raise QueryFailure("result_limit")
    return value


def execute_query(path: Path, sql: str, max_rows: int) -> QueryRows:
    if type(max_rows) is not int or not 1 <= max_rows <= MAX_ROWS:
        raise QueryFailure("result_limit")
    approved = validate_query(sql)
    try:
        connection = open_readonly_database(path)
    except duckdb.Error:
        raise QueryFailure("database_unavailable") from None
    with connection:
        try:
            metadata = connection.execute("SELECT dataset_version, synthetic FROM dataset_metadata").fetchall()
        except duckdb.Error:
            raise QueryFailure("database_unavailable") from None
        if metadata != [(DATASET.dataset_version, DATASET.synthetic)]:
            raise QueryFailure("database_unavailable")
        started = perf_counter()
        try:
            # The only interpolated SQL is the DuckDB dialect emitted by the policy validator.
            result = connection.execute(
                f"SELECT * FROM ({approved.sql}) AS _insight_query LIMIT {max_rows + 1}"
            )
            columns = [column[0] for column in result.description]
            if len(columns) > MAX_COLUMNS or any(len(name.encode("utf-8")) > 128 for name in columns):
                raise QueryFailure("result_limit")
            column_types = [str(column[1]) for column in result.description]
            rows = []
            size = 2
            truncated = False
            for _ in range(max_rows + 1):
                row = result.fetchone()
                if row is None:
                    break
                if len(rows) == max_rows:
                    truncated = True
                    break
                encoded = [_encode_cell(value) for value in row]
                size += 1 + len(json.dumps(encoded, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
                if size > MAX_RESULT_BYTES:
                    truncated = True
                    break
                rows.append(encoded)
        except duckdb.OutOfMemoryException:
            raise QueryFailure("query_resource_limit") from None
        except duckdb.PermissionException:
            raise QueryFailure("query_permission") from None
        except duckdb.Error as error:
            raise QueryFailure("query_error", str(error)) from None
    return QueryRows(
        columns=columns,
        column_types=column_types,
        rows=rows,
        row_count=len(rows),
        truncated=truncated,
        tables=approved.tables,
        execution_ms=round((perf_counter() - started) * 1000, 3),
    )


def main() -> None:
    request = json.load(sys.stdin.buffer)
    try:
        result = execute_query(Path(request["database"]), request["sql"], request["max_rows"])
    except (PolicyError, QueryFailure) as failure:
        detail = getattr(failure, "detail", None)
        response = json.dumps({"error": failure.code, **({"detail": detail} if detail else {})})
    else:
        response = result.model_dump_json()
    sys.stdout.buffer.write(response.encode("utf-8"))


if __name__ == "__main__":
    main()
