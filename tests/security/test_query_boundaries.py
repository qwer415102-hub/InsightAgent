import asyncio
from pathlib import Path
from threading import Event
from time import perf_counter

import duckdb
import pytest

from insight_agent.database.connection import open_readonly_database
from insight_agent.database.demo import create_database
from insight_agent.mcp_server import runner
from insight_agent.mcp_server import server as tool_server
from insight_agent.mcp_server.contracts import QueryFailure


def test_readonly_connection_has_independent_engine_guards(tmp_path):
    database = tmp_path / "synth-v1.duckdb"
    create_database(database)
    sentinel = tmp_path / "local_fixture.csv"
    sentinel.write_text("item\nfixture-only\n", encoding="utf-8")
    with open_readonly_database(database) as connection:
        actual = dict(connection.execute("""
            SELECT name, value FROM duckdb_settings() WHERE name IN (
                'access_mode', 'enable_external_access', 'lock_configuration', 'autoload_known_extensions',
                'autoinstall_known_extensions', 'max_temp_directory_size', 'python_enable_replacements'
            )
        """).fetchall())
        assert actual == {
            "access_mode": "read_only",
            "enable_external_access": "false",
            "lock_configuration": "true",
            "autoload_known_extensions": "false",
            "autoinstall_known_extensions": "false",
            "max_temp_directory_size": "0 bytes",
            "python_enable_replacements": "false",
        }
        with pytest.raises(duckdb.Error, match="read-only"):
            connection.execute("CREATE TABLE fixture_only (id INT)")
        with pytest.raises(duckdb.Error, match="file system operations are disabled"):
            connection.execute("SELECT * FROM read_csv(?)", [str(sentinel)])


def test_worker_is_terminated_and_reaped_on_deadline(monkeypatch, tmp_path):
    children = []
    popen = runner.subprocess.Popen

    def track_process(*args, **kwargs):
        assert "LLM_API_KEY" not in kwargs["env"]
        child = popen(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setenv("LLM_API_KEY", "temporary-fixture-only")
    monkeypatch.setattr(runner.subprocess, "Popen", track_process)
    started = perf_counter()
    with pytest.raises(QueryFailure) as failure:
        runner.run_query(tmp_path / "timeout.duckdb", "SELECT 1", max_rows=1, timeout=0.001)
    assert failure.value.code == "query_timeout"
    child, = children
    assert child.poll() is not None
    assert perf_counter() - started < 5.0


def test_cancellation_keeps_the_single_worker_slot_occupied(monkeypatch, tmp_path: Path):
    database = tmp_path / "synth-v1.duckdb"
    create_database(database)
    started, release, finished = Event(), Event(), Event()

    def controlled_worker(*args):
        started.set()
        try:
            if not release.wait(5):
                raise RuntimeError("Test did not release the worker.")
            return runner.run_query(*args)
        finally:
            finished.set()

    monkeypatch.setattr(tool_server, "run_query", controlled_worker)

    async def check():
        service = tool_server.create_server(database)
        arguments = {"sql": "SELECT COUNT(*) FROM orders"}
        first = asyncio.create_task(service.call_tool("execute_readonly_sql", arguments))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            denied = await service.call_tool("execute_readonly_sql", arguments)
            assert denied.is_error and denied.meta["code"] == "query_busy"
        finally:
            release.set()
            assert await asyncio.to_thread(finished.wait, 10)

    asyncio.run(check())
