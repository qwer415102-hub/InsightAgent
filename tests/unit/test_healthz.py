from fastapi.testclient import TestClient

from insight_agent.api.main import create_app


def test_healthz_returns_only_service_status(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INSIGHT_AGENT_APP_NAME", "P0 Test")
    monkeypatch.setenv("LLM_API_KEY", "fixture-secret")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    with TestClient(create_app()) as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {"status": "ok", "service": "P0 Test"}
