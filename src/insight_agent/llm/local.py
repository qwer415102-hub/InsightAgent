import json
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, SecretStr

from insight_agent.config import Settings
from insight_agent.llm.protocol import Completion, ModelError

MAX_RESPONSE_BYTES = 128 * 1024


def _token_count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


class ChatCompletions:
    structured_responses = True
    timeout = 20

    def __init__(self, url: str, model: str, key: SecretStr | None, transport: httpx.AsyncBaseTransport | None):
        self._url = url
        self._model = model
        self._key = key
        self._transport = transport
        self._schema_supported = True

    async def complete(self, system: str, payload: dict, max_tokens: int, *,
                       response_model: type[BaseModel] | None = None) -> Completion:
        headers = {"Accept-Encoding": "identity"}
        secret = self._key.get_secret_value() if self._key else ""
        if secret:
            headers["Authorization"] = f"Bearer {secret}"
        request = {
            "model": self._model,
            "stream": False,
            "temperature": 0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        }
        schema = response_model.model_json_schema() if response_model else None

        def use_json_object() -> None:
            request["response_format"] = {"type": "json_object"}
            if schema is not None:
                request["messages"][0]["content"] = (
                    system + "\nReturn a JSON object matching this JSON Schema. "
                    + json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
                )

        if schema is not None and self._schema_supported:
            request["response_format"] = {"type": "json_schema", "json_schema": {
                "name": response_model.__name__, "strict": True, "schema": schema,
            }}
        else:
            use_json_object()
        self._configure_request(request)
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout, trust_env=False, follow_redirects=False, transport=self._transport
            ) as client:
                content = await self._send(client, request, headers)
                if content is None:
                    self._schema_supported = False
                    use_json_object()
                    content = await self._send(client, request, headers)
        except httpx.TimeoutException:
            raise ModelError("llm_timeout") from None
        except httpx.HTTPError:
            raise ModelError("llm_unavailable") from None

        try:
            body = json.loads(content)
            text = body["choices"][0]["message"]["content"]
            if not isinstance(text, str) or secret and secret in text:
                raise TypeError
            usage = body.get("usage") or {}
            return Completion(text, _token_count(usage.get("prompt_tokens")),
                              _token_count(usage.get("completion_tokens")), _token_count(usage.get("total_tokens")))
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise ModelError("llm_bad_response") from None

    def _configure_request(self, request: dict) -> None:
        pass

    async def _send(self, client: httpx.AsyncClient, request: dict, headers: dict) -> bytearray | None:
        return await self._request(client, request, headers)

    async def _request(self, client: httpx.AsyncClient, request: dict, headers: dict) -> bytearray | None:
        content = bytearray()
        async with client.stream("POST", self._url, json=request, headers=headers) as response:
            may_fallback = response.status_code in {400, 422} and request["response_format"]["type"] == "json_schema"
            if not may_fallback:
                response.raise_for_status()
            async for chunk in response.aiter_bytes():
                if len(content) + len(chunk) > MAX_RESPONSE_BYTES:
                    raise ModelError("llm_bad_response")
                content.extend(chunk)
            if may_fallback:
                message = content.decode("utf-8", errors="replace").lower()
                if "json_schema" in message and any(
                    term in message for term in ("unsupported", "not supported", "not implemented", "unknown variant",
                                                  "unknown format of response_format")
                ):
                    return None
                response.raise_for_status()
        return content


class LocalLLM(ChatCompletions):
    """OpenAI-compatible Chat Completions against a configured loopback service."""

    mode = "openai-compatible-local"

    def __init__(self, settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None):
        if settings.llm_base_url is None or not settings.llm_model:
            raise ModelError("llm_unconfigured")
        url = urlsplit(str(settings.llm_base_url))
        if (
            url.scheme not in {"http", "https"}
            or url.hostname not in {"127.0.0.1", "::1", "localhost"}
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
        ):
            raise ModelError("llm_endpoint_denied")
        host = "127.0.0.1" if url.hostname == "localhost" else url.netloc
        if url.hostname == "localhost" and url.port is not None:
            host = f"{host}:{url.port}"
        endpoint = f"{url.scheme}://{host}{url.path.rstrip('/')}/chat/completions"
        super().__init__(endpoint, settings.llm_model, settings.llm_api_key, transport)
