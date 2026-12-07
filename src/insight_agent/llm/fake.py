from collections import deque
from collections.abc import Iterable

from insight_agent.llm.protocol import Completion, ModelError


class FakeLLM:
    """Deterministic, offline language model adapter for tests."""

    mode = "fake"

    def __init__(self, responses: Iterable[str] | None = None):
        self._responses = None if responses is None else deque(responses)

    async def generate(self, prompt: str) -> str:
        if self._responses is None:
            return "这是 FakeLLM 的固定测试响应。"
        if not self._responses:
            raise ModelError("llm_fixture_exhausted")
        return self._responses.popleft()

    async def complete(self, system: str, payload: dict, max_tokens: int) -> Completion:
        return Completion(await self.generate(system))
