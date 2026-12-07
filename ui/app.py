import streamlit as st

from insight_agent.agent.demo import ANALYSIS_QUESTION, FAILURE_QUESTION, REPAIR_QUESTION
from insight_agent.agent.state import AgentResult
from insight_agent.api.client import APIError, submit_query
from insight_agent.database.schema import DATASET

_EXAMPLES = {
    "月度趋势与环比": ANALYSIS_QUESTION,
    "修复后返回趋势": REPAIR_QUESTION,
    "配送字段缺失": FAILURE_QUESTION,
}
_STATUS = {
    "ok": "分析完成",
    "partial": "部分结果可用",
    "empty": "未找到匹配记录",
    "failed": "分析失败",
    "refused": "请求已拒绝",
    "clarify": "需要补充查询条件",
}
_ERRORS = {
    "invalid_request": "请输入有效的分析问题。",
    "llm_unconfigured": "本地模型尚未配置。可以切换到演示模式。",
    "llm_endpoint_denied": "模型配置需要指向本机回环地址。",
    "llm_unavailable": "暂时无法访问本地模型服务。",
    "llm_fixture_exhausted": "演示模式可从侧栏载入已准备的问题。",
    "query_error": "数据库无法执行当前查询。请检查请求中的字段或统计口径。",
    "query_timeout": "数据库查询达到时限，已停止。",
    "task_timeout": "本次分析达到总时限，已停止。",
    "unsafe_request": "请求超出合成数据的只读范围。",
    "denied_sql": "生成的查询超出 SQL 白名单。",
    "outside_dataset": "问题中的时间超出合成数据覆盖范围。",
    "agent_busy": "另一个分析正在运行，请稍后再提交。",
    "api_unavailable": "无法连接本地分析 API，请先启动 FastAPI。",
    "api_timeout": "等待本地分析 API 响应超时。",
    "analysis_failed": "本次分析暂时无法完成。",
}
_NODES = {
    "parse_intent": "意图识别",
    "schema_retrieval": "选择业务表",
    "plan_task": "规划查询",
    "generate_sql": "生成 SQL",
    "validate_sql": "校验 SQL",
    "mcp_query_sql": "执行 MCP 查询",
    "classify_error": "分类错误",
    "repair_sql": "修复 SQL",
    "analyze_results": "计算统计",
    "build_chart_specs": "构建图表",
    "verify_evidence": "核对证据",
    "answer": "整理答复",
    "final_report": "生成报告",
    "task_timeout": "到达任务时限",
}


def _load_example():
    st.session_state.question = _EXAMPLES[st.session_state.example]


def _error(code: str) -> str:
    return f"{_ERRORS.get(code, '请查看执行轨迹。')}（{code}）"


def _render_result(result: AgentResult):
    title = _STATUS[result.status]
    if result.status == "ok":
        st.success(title)
    elif result.status in {"failed", "refused"}:
        st.error(title)
    else:
        st.warning(title)
    if result.error_type:
        st.text(_error(result.error_type))
    st.caption(f"运行编号 {result.run_id}")
    metrics = st.columns(4)
    metrics[0].metric("总耗时", f"{result.elapsed_ms / 1000:.2f} 秒")
    metrics[1].metric("SQL 修复次数", result.retry_count)
    metrics[2].metric("MCP 调用", result.tool_calls)
    metrics[3].metric("模型调用", result.model_calls)

    overview, trace, sql = st.tabs(["结果与报告", "执行轨迹", "SQL 与证据"])
    with overview:
        for chart in result.charts:
            st.plotly_chart(chart.figure, theme=None, width="stretch")
            st.caption(f"图表证据 {chart.query_id}")
        st.markdown(result.report_markdown or result.answer)
        download = st.columns(2)
        download[0].download_button(
            "下载 Markdown", result.report_markdown or result.answer,
            f"{result.run_id}.md", mime="text/markdown", on_click="ignore",
        )
        download[1].download_button(
            "下载 JSON", result.model_dump_json(indent=2),
            f"{result.run_id}.json", mime="application/json", on_click="ignore",
        )
    with trace:
        st.subheader("节点耗时与错误")
        st.table([
            {
                "步骤": _NODES.get(event.node, event.node),
                "耗时（ms）": round(event.elapsed_ms, 2),
                "累计修复": event.retry_count,
                "错误类别": event.error_type or "—",
            }
            for event in result.trace
        ])
    with sql:
        if not result.evidence:
            st.info("本次运行未产生可用查询结果。")
        for evidence in result.evidence:
            query = evidence.result
            with st.expander(f"查询 {query.query_id}", expanded=True):
                st.code(evidence.sql, language="sql")
                st.caption(f"{query.row_count} 行 · {'已截断' if query.truncated else '完整结果'}")
                st.dataframe(
                    [dict(zip(query.columns, row, strict=True)) for row in query.rows],
                    column_order=query.columns, hide_index=True, width="stretch",
                )


def main():
    st.set_page_config(page_title="InsightAgent", layout="wide")
    st.title("InsightAgent")
    st.caption("合成电商分析工作台")
    st.session_state.setdefault("question", ANALYSIS_QUESTION)
    with st.sidebar:
        st.header("查询设置")
        dataset_id = st.selectbox("数据集", [DATASET.dataset_version], format_func=lambda _: "合成电商 · synth-v1")
        st.caption(f"{DATASET.covered_from} 至 {DATASET.as_of_date}")
        mode = st.radio("模型模式", ("fake", "local"), format_func=lambda value: {
            "fake": "离线演示", "local": "本地模型",
        }[value])
        st.selectbox("示例问题", list(_EXAMPLES), key="example", on_change=_load_example)

    with st.form("analysis"):
        question = st.text_area("分析问题", key="question", max_chars=2000)
        submitted = st.form_submit_button("运行分析", type="primary")
    if submitted:
        submission = (dataset_id, mode, question.strip())
        saved = st.session_state.get("result")
        if (
            submission != st.session_state.get("submission")
            or saved is None
            or saved.status not in {"ok", "partial", "empty"}
        ):
            st.session_state.submission = submission
            st.session_state.result = None
            st.session_state.error = None
            if not submission[2]:
                st.session_state.error = "invalid_request"
            else:
                with st.spinner("正在执行分析…"):
                    try:
                        st.session_state.result = submit_query(*submission)
                    except APIError as error:
                        st.session_state.error = error.code
    if st.session_state.get("error"):
        st.error(_error(st.session_state.error))
    if st.session_state.get("result") is not None:
        _render_result(st.session_state.result)


if __name__ == "__main__":
    main()
