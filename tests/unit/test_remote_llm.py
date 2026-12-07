import asyncio
import json

import httpx
import pytest

from insight_agent.agent.state import Plan
from insight_agent.llm.protocol import ModelError
from insight_agent.llm.remote import RemoteLLM, RemoteSettings


def configured(base="https://provider.example/v1", key="fixture-remote-secret"):
    return RemoteSettings(_env_file=None, remote_llm_base_url=base, remote_llm_api_key=key,
                          remote_llm_model="fixture-model")


def test_remote_schema_fallback_cached_and_usage_reported():
    seen = []

    def respond(request):
        assert str(request.url) == "https://provider.example/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer fixture-remote-secret"
        payload = json.loads(request.content)
        seen.append(payload["response_format"]["type"])
        if seen[-1] == "json_schema":
            return httpx.Response(400, json={"message": "unknown variant 'json_schema', expected json_object"})
        assert '"tasks"' in payload["messages"][0]["content"]
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"decision":"clarify","tasks":[]}'}}],
            "usage": {"prompt_tokens": 33, "completion_tokens": 10, "total_tokens": 43},
        })

    model = RemoteLLM(configured(), transport=httpx.MockTransport(respond))
    for _ in range(2):
        result = asyncio.run(model.complete("Plan", {}, 64, response_model=Plan))
        assert (result.input_tokens, result.output_tokens, result.total_tokens) == (33, 10, 43)
    assert seen == ["json_schema", "json_object", "json_object"]


@pytest.mark.parametrize(("status", "expected", "calls"),
                         [(429, "llm_unavailable", 4), (503, "llm_unavailable", 4),
                          (400, "llm_unavailable", 1), (401, "llm_auth", 1), (402, "llm_balance", 1),
                          (302, "llm_unavailable", 1), (None, "llm_timeout", 4)])
def test_remote_retry_classification(status, expected, calls, monkeypatch):
    delays = []
    seen = []

    async def sleep(delay):
        delays.append(delay)

    def respond(request):
        seen.append(request.url.host)
        if status is None:
            raise httpx.ReadTimeout("fixture-remote-secret")
        return httpx.Response(status, headers={"Location": "https://other.example/"}, text="fixture-remote-secret")

    monkeypatch.setattr("insight_agent.llm.remote.asyncio.sleep", sleep)
    model = RemoteLLM(configured(), transport=httpx.MockTransport(respond))
    with pytest.raises(ModelError, match=expected) as error:
        asyncio.run(model.complete("Plan JSON", {}, 64, response_model=Plan))
    assert "fixture-remote-secret" not in str(error.value)
    assert seen == ["provider.example"] * calls
    assert delays == ([0.5, 1, 2] if calls == 4 else [])


@pytest.mark.parametrize("url", ["http://provider.example/v1", "https://127.0.0.1/v1",
                                "https://user:pass@provider.example/v1", "https://provider.example/?key=123"])
def test_remote_denies_unsafe_endpoint(url):
    with pytest.raises(ModelError, match="llm_endpoint_denied"):
        RemoteLLM(configured(url))


def test_remote_requires_credential_and_rejects_credential_echo():
    with pytest.raises(ModelError, match="llm_unconfigured"):
        RemoteLLM(configured(key=""))
    model = RemoteLLM(configured(), transport=httpx.MockTransport(lambda _: httpx.Response(
        200, json={"choices": [{"message": {"content": "fixture-remote-secret"}}]}
    )))
    with pytest.raises(ModelError, match="llm_bad_response"):
        asyncio.run(model.complete("Plan JSON", {}, 64))
