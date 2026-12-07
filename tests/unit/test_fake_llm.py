import asyncio

from insight_agent.llm.fake import FakeLLM


def test_fake_llm_returns_same_fixed_response_for_different_prompts():
    llm = FakeLLM()

    assert asyncio.run(llm.generate("第一条问题")) == "这是 FakeLLM 的固定测试响应。"
    assert asyncio.run(llm.generate("另一条问题")) == "这是 FakeLLM 的固定测试响应。"
