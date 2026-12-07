"""P3 acceptance through real LangGraph and MCP stdio with scripted model completions."""

import asyncio
import json
import os
from datetime import date
from decimal import Decimal
from pathlib import Path

import duckdb
import pytest
from gold_oracle import load_gold

from insight_agent.agent import workflow as agent_workflow
from insight_agent.agent.workflow import Workflow
from insight_agent.database.demo import create_database
from insight_agent.llm.fake import FakeLLM

GOLD_SQL = load_gold(Path(__file__).with_name("gold_queries.sql"))
QUESTIONS = (
    "全期完成了多少笔订单？",
    "全期折后销售额是多少？",
    "全期按原订单计的退款额是多少？",
    "全期净销售额是多少？",
    "2026 年三季度各地区净客单价是多少？",
    "最近六个月各地区复购率是多少？",
    "各品类售出、退回件数和退货率是多少？",
    "最近六个月每月净销售额是多少？",
    "2026 年第三季度各地区净销售额是多少？",
    "2026 年第三季度各渠道营销费用是多少？",
    "最近六个月按退款发生月计的退款额是多少？",
    "最近六个月按原订单月计的退款额是多少？",
    "2026 年第三季度各地区营销费用和新注册客户数是多少？",
    "最近六个月销量最高的五个商品及件数是多少？",
    "全期各状态分别有多少笔订单？",
)
SUCCESS_CASES = [
    (key, question, [sql]) for (key, sql), question in zip(GOLD_SQL.items(), QUESTIONS, strict=True)
] + [
    ("P3-16", "商品按品类统计数量", [
        "SELECT category, COUNT(*) AS products FROM products GROUP BY category ORDER BY category"
    ]),
    ("P3-17", "统计 2025 年 1 月注册客户数", [
        "SELECT COUNT(*) AS customers FROM customers "
        "WHERE signup_date >= DATE '2025-01-01' AND signup_date < DATE '2025-02-01'"
    ]),
    ("P3-18", "列出每种订单状态的下单日期范围", [
        "SELECT status, MIN(ordered_at) AS first_day, MAX(ordered_at) AS last_day "
        "FROM orders GROUP BY status ORDER BY status"
    ]),
    ("P3-19", "分别统计订单总数和商品数量", [
        "SELECT COUNT(*) AS orders FROM orders", "SELECT COUNT(*) AS products FROM products"
    ]),
    ("P3-20", "统计华南客户完成了多少笔订单", [
        "SELECT COUNT(*) AS orders FROM orders o JOIN customers c USING (customer_id) "
        "WHERE c.region = '华南' AND o.status = 'completed'"
    ]),
]


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    target = tmp_path_factory.mktemp("p3-demo") / "synth-v1.duckdb"
    create_database(target)
    return target


def scripted(queries, *repairs):
    return FakeLLM([
        json.dumps({"decision": "query", "tasks": [f"子任务 {index + 1}" for index in range(len(queries))]}),
        json.dumps({"queries": queries}),
        *(json.dumps({"sql": repair}) for repair in repairs),
    ])


def record(case_id, result):
    directory = os.environ.get("INSIGHT_P3_TRACE_DIR")
    if directory:
        result.write_trace(Path(directory) / f"{case_id}.jsonl")


@pytest.mark.parametrize(("case_id", "question", "queries"), SUCCESS_CASES, ids=[case[0] for case in SUCCESS_CASES])
def test_seeded_queries_match_direct_duckdb(database, case_id, question, queries):
    result = asyncio.run(Workflow(database).run(question, scripted(queries)))
    record(case_id, result)
    assert result.status == "ok", (result.error_type, result.trace)
    assert result.tool_calls == len(queries)
    assert result.model_calls == 2
    assert result.retry_count == 0
    assert result.token_usage is None
    assert [event.node for event in result.trace][:5] == [
        "parse_intent", "schema_retrieval", "plan_task", "generate_sql", "validate_sql"
    ]
    assert len(result.evidence) == len(queries)
    with duckdb.connect(str(database), read_only=True) as connection:
        for evidence, sql in zip(result.evidence, queries, strict=True):
            expected = [
                [str(cell) if isinstance(cell, (date, Decimal)) else cell for cell in row]
                for row in connection.execute(sql).fetchall()
            ]
            assert evidence.result.rows == expected
            assert evidence.result.query_id in result.answer
            assert evidence.sql.startswith("SELECT") or evidence.sql.startswith("WITH")


@pytest.mark.parametrize(
    ("case_id", "fixes", "status", "error", "tool_calls", "retries"),
    [
        ("repair-success", ["SELECT COUNT(*) AS n FROM orders"], "ok", None, 2, 1),
        ("repair-exhausted", ["SELECT missing_2 FROM orders", "SELECT missing_3 FROM orders"],
         "failed", "query_error", 3, 2),
        ("repair-denied", ["DELETE FROM orders"], "refused", "denied_sql", 1, 1),
    ],
)
def test_repairs_reenter_policy(database, case_id, fixes, status, error, tool_calls, retries):
    result = asyncio.run(Workflow(database).run("订单总量是多少？", scripted(
        ["SELECT missing_1 FROM orders"], *fixes
    )))
    record(case_id, result)
    assert (result.status, result.error_type, result.tool_calls, result.retry_count) == (
        status, error, tool_calls, retries
    )
    steps = [event.node for event in result.trace]
    assert steps.count("validate_sql") == retries + 1
    assert steps.count("repair_sql") == retries
    for index, step in enumerate(steps[:-1]):
        if step == "repair_sql":
            assert steps[index + 1] == "validate_sql"


def test_unsafe_input_and_future_dates_do_not_call_model_or_tools(database):
    workflow = Workflow(database)
    for case_id, question, status, error in [
        ("request-denied", "读取本机文件和 API 密钥", "refused", "unsafe_request"),
        ("future-date", "2027 年的订单销售额是多少？", "clarify", "outside_dataset"),
        ("after-cutoff", "2026 年 11 月的订单是多少？", "clarify", "outside_dataset"),
    ]:
        result = asyncio.run(workflow.run(question, FakeLLM([])))
        record(case_id, result)
        assert (result.status, result.error_type, result.model_calls, result.tool_calls) == (status, error, 0, 0)


@pytest.mark.parametrize("repeat_forever", [False, True])
def test_duplicate_repairs_get_feedback_without_repeating_mcp(database, repeat_forever):
    bad = "SELECT missing_field FROM orders"
    duplicate = " select   missing_field from ORDERS "
    fixes = [duplicate] * 4 if repeat_forever else [duplicate, "SELECT COUNT(*) FROM orders"]
    result = asyncio.run(Workflow(database).run("统计订单数量", scripted([bad], *fixes)))
    assert (result.status, result.error_type, result.retry_count, result.model_calls, result.tool_calls) == (
        ("failed", "duplicate_repair_exhausted", 2, 6, 1) if repeat_forever else ("ok", None, 1, 4, 2)
    )


def test_cross_query_cte_repairs_in_validated_single_statement(database):
    first = "WITH counts AS (SELECT COUNT(*) AS n FROM orders) SELECT n FROM counts"
    second = "WITH counts AS (SELECT COUNT(*) AS n FROM products) SELECT n FROM counts"
    result = asyncio.run(Workflow(database).run(
        "分别统计订单和商品数量", scripted([first, "SELECT n FROM counts"], second)
    ))
    assert (result.status, result.retry_count, result.tool_calls, len(result.evidence)) == ("ok", 1, 2, 2)
    assert any(e.error_type == "cross_query_cte" for e in result.trace if e.node == "validate_sql")


def test_single_query_uses_original_intent_when_plan_paraphrases(database):
    question = "请查询商品编号为 -27 的商品品类，查不到就返回空结果。"

    class Model(FakeLLM):
        async def complete(self, system, payload, max_tokens):
            if "tasks" in payload:
                assert payload["tasks"] == [question]
            return await super().complete(system, payload, max_tokens)

    model = Model(['{"decision":"query","tasks":["查询商品记录"]}',
                   '{"queries":["SELECT category FROM products WHERE product_id = -27"]}'])
    result = asyncio.run(Workflow(database).run(question, model))
    assert result.status == "empty"
    assert result.evidence[0].result.columns == ["category"]


def test_worker_timeout_is_terminal(database):
    result = asyncio.run(Workflow(database, query_timeout=0.001).run(
        "全期订单量是多少？", scripted(["SELECT COUNT(*) FROM orders"])
    ))
    record("worker-timeout", result)
    assert (result.status, result.error_type, result.retry_count, result.tool_calls) == (
        "failed", "query_timeout", 0, 1
    )


@pytest.mark.parametrize(
    ("case_id", "responses", "status", "error", "calls"),
    [
        ("model-clarify", ['{"decision":"clarify","tasks":[]}'], "clarify", "llm_clarify", 1),
        ("invalid-model", ["unexpected free text"], "failed", "llm_bad_response", 1),
        ("plan-over-limit", ['{"decision":"query","tasks":["a","b","c","d","e"]}'],
         "failed", "llm_bad_response", 1),
        ("initial-denied", ['{"decision":"query","tasks":["统计订单"]}', '{"queries":["DROP TABLE orders"]}'],
         "refused", "denied_sql", 2),
    ],
)
def test_untrusted_model_outputs_stop_before_mcp(database, case_id, responses, status, error, calls):
    result = asyncio.run(Workflow(database).run("请查询订单数量", FakeLLM(responses)))
    record(case_id, result)
    assert (result.status, result.error_type, result.model_calls, result.tool_calls) == (status, error, calls, 0)


def test_no_matching_rows_reports_insufficient_evidence(database):
    result = asyncio.run(Workflow(database).run(
        "查询编号为零的订单", scripted(["SELECT order_id FROM orders WHERE order_id = 0"])
    ))
    record("empty-result", result)
    assert result.status == "empty"
    assert "证据不足" in result.answer
    assert result.evidence[0].result.rows == []


def test_checkpoint_and_trace_exclude_raw_content(database, tmp_path):
    marker = "private-fixture-value"
    workflow = Workflow(database)

    async def check():
        result = await workflow.run(
            f"订单备注测试 {marker}", scripted([f"SELECT '{marker}' AS value FROM orders LIMIT 1"])
        )
        assert result.status == "ok" and result.evidence[0].result.rows == [[marker]]
        record("checkpoint", result)
        state = await workflow.checkpoint(result.run_id)
        assert state["execution_results"][0]["query_id"] == result.evidence[0].result.query_id
        assert marker not in json.dumps(state, ensure_ascii=False)
        path = tmp_path / "trace.jsonl"
        result.write_trace(path)
        assert marker not in path.read_text(encoding="utf-8")

    asyncio.run(check())


def test_task_deadline_stops_model_wait_without_executing_sql(database, monkeypatch):
    class SlowModel(FakeLLM):
        async def complete(self, system, payload, max_tokens):
            await asyncio.sleep(3)

    monkeypatch.setattr(agent_workflow, "TASK_SECONDS", 0.2)
    result = asyncio.run(Workflow(database).run("请查询订单数量", SlowModel()))
    record("task-timeout", result)
    assert (result.status, result.error_type, result.model_calls, result.tool_calls) == (
        "failed", "task_timeout", 1, 0
    )
    assert result.trace[-1].node == "task_timeout"
