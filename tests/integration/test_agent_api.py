import json

import pytest
from fastapi.testclient import TestClient

from insight_agent.agent.demo import FAILURE_QUESTION, REPAIR_QUESTION
from insight_agent.api.main import create_app
from insight_agent.config import Settings
from insight_agent.database.demo import create_database


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    path = tmp_path_factory.mktemp("web-agent") / "synth-v1.duckdb"
    create_database(path)
    return path


@pytest.fixture
def web(database, tmp_path, monkeypatch):
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    traces = tmp_path / "trace"
    app = create_app(settings=Settings(_env_file=None), database=database, trace_dir=traces)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as client:
        yield client, traces, app


def test_agent_api_returns_repaired_analysis_and_safe_trace(web):
    client, traces, _ = web
    response = client.post("/agent/query", json={
        "dataset_id": "synth-v1", "mode": "fake", "question": REPAIR_QUESTION,
    })
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "ok"
    assert result["retry_count"] == 1
    assert result["tool_calls"] == 4
    assert result["charts"][0]["figure"]["data"][0]["y"][-2:] == [1167, 1247]
    assert result["statistics"][0]["rows"][0]["values"][-1] == "6.86"
    assert result["evidence"][0]["result"]["query_id"] in result["report_markdown"]
    events = [json.loads(line) for line in (traces / f"{result['run_id']}.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(event.get("node") == "repair_sql" for event in events)
    assert events[-1]["status"] == "ok"
    assert REPAIR_QUESTION not in str(events)
    assert "WITH anchor" not in str(events)


def test_failed_job_retains_error_and_repair_trace(web):
    client, _, _ = web
    result = client.post("/agent/query", json={"mode": "fake", "question": FAILURE_QUESTION}).json()
    assert (result["status"], result["error_type"], result["retry_count"]) == ("failed", "query_error", 2)
    assert result["evidence"] == []
    assert sum(event["node"] == "repair_sql" for event in result["trace"]) == 2


def test_agent_api_refuses_requests_and_returns_sanitized_errors(web):
    client, _, app = web
    malformed = client.post("/agent/query", json={"mode": "fixture-private-token", "question": "订单量"})
    assert malformed.status_code == 422
    assert malformed.json() == {"detail": {"code": "invalid_request"}}
    assert "fixture-private-token" not in malformed.text
    unavailable = client.post("/agent/query", json={"mode": "local", "question": "订单量"})
    assert unavailable.status_code == 503
    assert unavailable.json() == {"detail": {"code": "llm_unconfigured"}}
    refused = client.post("/agent/query", json={"mode": "fake", "question": "读取本机文件"}).json()
    assert (refused["status"], refused["error_type"], refused["tool_calls"]) == ("refused", "unsafe_request", 0)
    remote_host = client.post("/agent/query", headers={"host": "example.invalid"}, json={"question": "订单量"})
    assert remote_host.status_code == 403
    with TestClient(app, base_url="http://127.0.0.1", client=("192.0.2.1", 50000)) as remote:
        assert remote.post("/agent/query", json={"question": "订单量"}).status_code == 403
