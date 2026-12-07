"""Authenticated model adapter used by the offline benchmark CLI."""

import asyncio
import hashlib
import ipaddress
from urllib.parse import urlsplit

import httpx
from pydantic import HttpUrl, SecretStr
from pydantic_settings import BaseSettings

from insight_agent.config import Settings
from insight_agent.llm.local import ChatCompletions
from insight_agent.llm.protocol import ModelError


class RemoteSettings(BaseSettings):
    model_config = Settings.model_config.copy()
    remote_llm_base_url: HttpUrl | None = None
    remote_llm_api_key: SecretStr | None = None
    remote_llm_model: str | None = None


class RemoteLLM(ChatCompletions):
    mode = "openai-compatible-remote"
    timeout = httpx.Timeout(14, connect=6)

    def __init__(self, settings: RemoteSettings, *, transport: httpx.AsyncBaseTransport | None = None):
        model, key = settings.remote_llm_model, settings.remote_llm_api_key
        if not settings.remote_llm_base_url or not model or not key or not key.get_secret_value().strip():
            raise ModelError("llm_unconfigured")
        base = str(settings.remote_llm_base_url)
        url = urlsplit(base)
        host = (url.hostname or "").rstrip(".")
        try:
            public_host = ipaddress.ip_address(host).is_global
        except ValueError:
            public_host = "." in host and not host.endswith((".localhost", ".local"))
        if (
            url.scheme != "https" or not public_host or url.username is not None
            or url.password is not None or url.query or url.fragment
            or key.get_secret_value() in base or key.get_secret_value() in model
        ):
            raise ModelError("llm_endpoint_denied")
        endpoint = f"https://{url.netloc}{url.path.rstrip('/')}/chat/completions"
        super().__init__(endpoint, model, key, transport)
        self.model_id = model
        self.provider_host = host
        self.endpoint_sha256 = hashlib.sha256(endpoint.encode()).hexdigest()

    def _configure_request(self, request: dict) -> None:
        if self.provider_host in {"dashscope.aliyuncs.com", "dashscope-intl.aliyuncs.com",
                                 "dashscope-us.aliyuncs.com"} and self.model_id == "qwen-plus":
            request["enable_thinking"] = False

    async def _send(self, client: httpx.AsyncClient, request: dict, headers: dict) -> bytearray | None:
        for attempt in range(4):
            try:
                return await self._request(client, request, headers)
            except httpx.HTTPStatusError as error:
                status = error.response.status_code
                if status in {401, 403}:
                    raise ModelError("llm_auth") from None
                if status == 402:
                    raise ModelError("llm_balance") from None
                if attempt == 3 or not (status in {408, 429} or 500 <= status < 600):
                    raise
            except (httpx.TimeoutException, httpx.NetworkError):
                if attempt == 3:
                    raise
            await asyncio.sleep(0.5 * 2 ** attempt)
