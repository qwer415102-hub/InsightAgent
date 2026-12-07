import json
import os
import subprocess
import sys
from pathlib import Path

from insight_agent.mcp_server.contracts import ERROR_MESSAGES, QueryFailure, QueryRows


def run_query(database: Path, sql: str, max_rows: int, timeout: float) -> QueryRows:
    # On Windows the process loader needs SystemRoot. Application credentials are excluded.
    environment = {name: os.environ[name] for name in ("SYSTEMROOT", "WINDIR") if name in os.environ}
    request = json.dumps({"database": str(database), "sql": sql, "max_rows": max_rows})
    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-m", "insight_agent.mcp_server.worker"],
            input=request.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=environment,
            timeout=timeout,
            check=True,
        )
    except subprocess.TimeoutExpired:
        # subprocess.run kills and reaps the child before raising TimeoutExpired.
        raise QueryFailure("query_timeout") from None
    except (OSError, subprocess.CalledProcessError):
        raise QueryFailure("worker_error") from None

    try:
        response = json.loads(completed.stdout)
        if isinstance(response, dict) and isinstance(response.get("error"), str):
            code = response["error"]
            raise QueryFailure(code if code in ERROR_MESSAGES else "worker_error", response.get("detail"))
        return QueryRows.model_validate(response)
    except ValueError:
        raise QueryFailure("worker_error") from None
