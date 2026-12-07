from pathlib import Path

from streamlit.testing.v1 import AppTest

from insight_agent.agent.demo import ANALYSIS_QUESTION
from insight_agent.agent.state import AgentResult
from insight_agent.api import client

APP = Path(__file__).resolve().parents[2] / "ui" / "app.py"


def test_form_reruns_and_unchanged_submission_reuse_success(monkeypatch):
    calls = []

    def submit(*arguments):
        calls.append(arguments)
        return AgentResult(
            run_id="fixture-run", dataset_id="synth-v1", model_mode="fake",
            status="ok", answer="fixture answer", evidence=[], trace=[], error_type=None,
            retry_count=0, model_calls=2, tool_calls=3, token_usage=None, elapsed_ms=123,
        )

    monkeypatch.setattr(client, "submit_query", submit)
    workbench = AppTest.from_file(str(APP)).run()
    assert not workbench.exception
    assert calls == []
    workbench.button("FormSubmitter:analysis-运行分析").click().run()
    assert not workbench.exception
    assert calls == [("synth-v1", "fake", ANALYSIS_QUESTION)]
    assert workbench.success[0].value == "分析完成"
    workbench.run()
    workbench.button("FormSubmitter:analysis-运行分析").click().run()
    assert not workbench.exception
    assert len(calls) == 1
    assert [tab.label for tab in workbench.tabs] == ["结果与报告", "执行轨迹", "SQL 与证据"]
