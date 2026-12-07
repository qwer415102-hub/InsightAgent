import asyncio
import json

import httpx
import pytest

from insight_agent.config import Settings
from insight_agent.agent.state import Plan, RunContext
from insight_agent.agent.workflow import _complete
from insight_agent.llm.local import LocalLLM
from insight_agent.llm.protocol import Completion, ModelError


def settings(**kwargs):
    return Settings(_env_file=None, llm_api_key="fixture-token", **kwargs)


def test_openai_compatible_request_and_actual_usage_fields():
    def fake_http(request):
        assert str(request.url) == "http://127.0.0.1:11434/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer fixture-token"
        payload = json.loads(request.content)
        assert payload["model"] == "test-qwen"
        assert payload["temperature"] == 0
        assert payload["max_tokens"] == 384
        assert payload["response_format"] == {"type": "json_object"}
        assert json.loads(payload["messages"][1]["content"]) == {"question": "订单量"}
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"decision":"clarify","tasks":[]}'}}],
            "usage": {"prompt_tokens": 33, "completion_tokens": 10},
        })

    model = LocalLLM(
        settings(llm_base_url="http://localhost:11434/v1", llm_model="test-qwen"),
        transport=httpx.MockTransport(fake_http),
    )
    response = asyncio.run(model.complete("Return JSON", {"question": "订单量"}, 384))
    assert (response.input_tokens, response.output_tokens) == (33, 10)
    assert json.loads(response.text)["decision"] == "clarify"


def test_outside_loopback_and_missing_settings_are_rejected(monkeypatch):
    for key in ("LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ModelError, match="llm_unconfigured"):
        LocalLLM(Settings(_env_file=None))
    with pytest.raises(ModelError, match="llm_endpoint_denied"):
        LocalLLM(settings(llm_base_url="https://example.invalid/v1", llm_model="test-qwen"))


def test_redirect_does_not_send_another_request():
    seen = []

    def redirect(request):
        seen.append(request.url)
        return httpx.Response(302, headers={"Location": "https://example.invalid/v1/chat/completions"})

    model = LocalLLM(
        settings(llm_base_url="http://127.0.0.1:11434/v1", llm_model="test-qwen"),
        transport=httpx.MockTransport(redirect),
    )
    with pytest.raises(ModelError, match="llm_unavailable"):
        asyncio.run(model.complete("Return JSON", {}, 10))
    assert len(seen) == 1


@pytest.mark.parametrize("unsupported", [True, False])
def test_strict_schema_and_explicit_only_downgrade(unsupported):
    formats = []

    def fake_http(request):
        fmt = json.loads(request.content)["response_format"]
        formats.append(fmt)
        if len(formats) == 1:
            assert fmt == {"type": "json_schema", "json_schema": {
                "name": "Plan", "strict": True, "schema": Plan.model_json_schema(),
            }}
            if unsupported:
                return httpx.Response(400, json={"error": {"message": "response_format json_schema is not supported"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"decision":"clarify","tasks":[]}'}}]})

    model = LocalLLM(settings(llm_base_url="http://127.0.0.1:11434/v1", llm_model="test-qwen"),
                     transport=httpx.MockTransport(fake_http))
    assert Plan.model_validate_json(asyncio.run(model.complete("Plan", {}, 64, response_model=Plan)).text).tasks == []
    assert [fmt["type"] for fmt in formats] == (["json_schema", "json_object"] if unsupported else ["json_schema"])


@pytest.mark.parametrize("valid_retry", [True, False])
def test_contract_feedback_is_bounded_and_contains_no_model_output(valid_retry):
    class BrokenPlanModel:
        structured_responses = True
        calls = []

        async def complete(self, system, payload, max_tokens, *, response_model):
            assert response_model is Plan
            self.calls.append(payload)
            if len(self.calls) == 2 and valid_retry:
                return Completion('{"decision":"query","tasks":["count orders"]}')
            return Completion('{"decision":"query","tasks":[{"subtask":"PRIVATE_OUTPUT"}]}')

    model = BrokenPlanModel()
    context = RunContext("count orders", model, None)
    run = _complete(context, Plan, "Plan", {"question": "count orders"}, 64)
    if valid_retry:
        assert asyncio.run(run).tasks == ["count orders"]
    else:
        with pytest.raises(ModelError, match="llm_bad_response"):
            asyncio.run(run)
    assert len(model.calls) == 2 and context.schema_retries == 1
    assert model.calls[-1]["contract_errors"] == [{"field": ["tasks", 0], "code": "string_type"}]
    assert "PRIVATE_OUTPUT" not in json.dumps(model.calls)
