import asyncio
import json
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import duckdb
import pytest
from gold_oracle import load_gold
from plotly.graph_objects import Figure

from insight_agent.agent import workflow as agent_workflow
from insight_agent.agent.workflow import Workflow
from insight_agent.database.demo import create_database
from insight_agent.llm.fake import FakeLLM
from insight_agent.mcp_client import open_client

GOLD = load_gold(Path(__file__).with_name("gold_queries.sql"))
YOY = """
SELECT CAST(DATE_TRUNC('month', ordered_at) AS DATE) AS month, COUNT(*) AS completed_orders
FROM orders
WHERE status = 'completed' AND (
  ordered_at BETWEEN DATE '2025-10-01' AND DATE '2025-10-31'
  OR ordered_at BETWEEN DATE '2026-10-01' AND DATE '2026-10-31'
)
GROUP BY 1 ORDER BY 1
"""
GROUP = """
SELECT channel, region, SUM(spend_amount) AS marketing_spend
FROM marketing_spend GROUP BY 1,2 ORDER BY 1,2
"""
CASES = [
    ("net-mom", "最近六个月净销售额趋势和环比", GOLD["G08"], "mom", ["month", "net_sales"], "line", "month", "net_sales"),
    ("refund-event-mom", "退款发生月趋势和环比", GOLD["G11"], "mom", ["month", "refund_event_total"], "line", "month", "refund_event_total"),
    ("refund-order-mom", "原订单月退款额趋势和环比", GOLD["G12"], "mom", ["month", "refund_total"], "line", "month", "refund_total"),
    ("region-net-top", "地区净销售额排序和图", GOLD["G09"], "top_k", ["region", "net_sales"], "bar", "region", "net_sales"),
    ("aov-describe", "2026 年三季度各地区客单价分布", GOLD["G05"], "describe", ["aov"], "bar", "region", "aov"),
    ("repeat-top", "地区复购率排序和图", GOLD["G06"], "top_k", ["region", "repeat_purchase_rate"], "bar", "region", "repeat_purchase_rate"),
    ("return-describe", "品类退货率分布和图", GOLD["G07"], "describe", ["return_rate"], "bar", "category", "return_rate"),
    ("product-top", "销量最高商品及其件数图", GOLD["G14"], "top_k", ["product_id", "units_sold"], "bar", "product_id", "units_sold"),
    ("completed-yoy", "2026 年 10 月订单量同比及图", YOY, "yoy", ["month", "completed_orders"], "line", "month", "completed_orders"),
    ("marketing-groups", "各渠道营销费用分组汇总与地区客户散点图", GROUP, "group_sum", ["channel", "marketing_spend"], None, None, None),
]


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    path = tmp_path_factory.mktemp("analysis") / "synth-v1.duckdb"
    create_database(path)
    return path


def _model(queries, analyses):
    return FakeLLM([
        json.dumps({"decision": "query", "tasks": ["查询并分析"] * len(queries)}),
        json.dumps({"queries": queries, "analyses": analyses}),
    ])


def _gold_stat(operation, values, labels):
    if operation in {"mom", "yoy"}:
        factor = (values[-1] - values[-2]) / values[-2] * Decimal(100)
        return [factor.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)]
    if operation == "describe":
        mean = (sum(values) / len(values)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
        return [len(values), min(values), max(values), sum(values), mean]
    if operation == "top_k":
        return sorted(values, reverse=True)[:3]
    groups = defaultdict(Decimal)
    for label, value in zip(labels, values, strict=True):
        groups[label] += value
    return list(groups.values())


@pytest.mark.parametrize("case", CASES, ids=[case[0] for case in CASES])
def test_compound_analysis_matches_native_sql(database, case):
    name, question, sql, operation, columns, chart_type, x, y = case
    queries = [sql]
    analyses = [{
        "query_index": 0,
        "statistics": {"operation": operation, "columns": columns, "k": 3},
    }]
    if chart_type:
        analyses[0]["chart"] = {"chart_type": chart_type, "x": x, "y": y}
    else:
        queries.append(GOLD["G13"])
        analyses.append({
            "query_index": 1, "chart": {"chart_type": "scatter", "x": "total", "y": "new_customers"}
        })
    result = asyncio.run(Workflow(database).run(question, _model(queries, analyses)))
    assert result.status == "ok", (name, result.error_type, result.analysis_issues, result.trace)
    assert (len(result.evidence), len(result.statistics), len(result.charts)) == (len(queries), 1, 1)
    assert result.tool_calls == len(queries) + 2
    assert {event.node for event in result.trace} >= {
        "analyze_results", "build_chart_specs", "verify_evidence", "final_report",
    }
    stats, = result.statistics
    chart, = result.charts
    assert stats.query_id == result.evidence[0].result.query_id
    assert chart.query_id == result.evidence[-1].result.query_id
    with duckdb.connect(str(database), read_only=True) as db:
        rows = db.execute(sql).fetchall()
        names = [column[0] for column in db.description]
        values = [Decimal(str(row[names.index(columns[-1])])) for row in rows]
        labels = [row[names.index(columns[0])] for row in rows]
        expected = _gold_stat(operation, values, labels)
        actual = (
            [Decimal(stats.rows[0].values[-1])] if operation in {"mom", "yoy"}
            else [Decimal(value) for value in stats.rows[0].values] if operation == "describe"
            else [Decimal(row.values[1]) for row in stats.rows]
        )
        assert actual == expected
        for row in stats.rows:
            assert row.source_rows and all(0 <= index < len(rows) for index in row.source_rows)
            if operation in {"top_k", "group_sum"}:
                assert all(labels[index] == row.values[0] for index in row.source_rows)
            elif operation in {"mom", "yoy"}:
                assert [str(labels[index]) for index in row.source_rows] == row.values[:2]
            else:
                assert row.source_rows == list(range(len(rows)))
        chart_rows = db.execute(queries[-1]).fetchall()
        assert sorted(chart.source_rows) == list(range(len(chart_rows)))
        names = [column[0] for column in db.description]
        trace, = Figure(chart.figure).data
        x_expected = [chart_rows[index][names.index(chart.x)] for index in chart.source_rows]
        for actual_x, expected_x in zip(trace.x, x_expected, strict=True):
            if isinstance(expected_x, (int, Decimal, float)):
                assert Decimal(str(actual_x)) == Decimal(str(expected_x))
            else:
                assert str(actual_x) == str(expected_x)
        assert [Decimal(str(value)) for value in trace.y] == [
            Decimal(str(chart_rows[index][names.index(chart.y)])) for index in chart.source_rows
        ]
    report = result.report_markdown
    assert "2026-10-31" in report and "SQL 证据" in report and "描述性" in report
    for entry in result.evidence:
        assert entry.result.query_id in report and entry.sql in report
    for row in stats.rows:
        assert str(row.values[-1]) in report
    if operation == "mom" and columns[-1] == "net_sales":
        assert "原订单" in report or "原单" in report


def test_missing_baseline_reports_limitation(database):
    sql = "SELECT DATE '2026-10-01' AS month, COUNT(*) AS completed_orders FROM orders"
    rule = {
        "query_index": 0,
        "statistics": {"operation": "yoy", "columns": ["month", "completed_orders"]},
        "chart": {"chart_type": "line", "x": "month", "y": "completed_orders"},
    }
    result = asyncio.run(Workflow(database).run("订单量同比和趋势", _model([sql], [rule])))
    assert result.status == "partial"
    assert [issue.code for issue in result.analysis_issues] == ["insufficient_evidence"] * 2
    assert not result.statistics and not result.charts
    assert "证据不足" in result.report_markdown
    assert result.evidence[0].result.query_id in result.report_markdown


def test_analytics_are_scoped_to_approved_complete_results(database):
    async def check():
        async with open_client(database) as client:
            query = await client.call_tool("execute_readonly_sql", {
                "sql": "SELECT order_id AS n FROM orders ORDER BY 1", "max_rows": 2,
            })
            query_id = query.structured_content["query_id"]
            result = await client.call_tool("compute_statistics", {
                "query_id": query_id, "operation": "describe", "columns": ["n"],
            })
            assert result.is_error and result.meta["code"] == "insufficient_evidence"
            query = await client.call_tool("execute_readonly_sql", {
                "sql": "SELECT 1 AS first, 2 AS second",
            })
            complete = query.structured_content["query_id"]
            rejected = await client.call_tool("create_chart_spec", {
                "query_id": complete, "chart_type": "bar", "x": "missing", "y": "second",
            })
            assert rejected.is_error and rejected.meta["code"] == "invalid_analysis_columns"
            rejected = await client.call_tool("compute_statistics", {
                "query_id": complete, "operation": "python", "columns": ["first"],
            })
            assert rejected.is_error
            unsafe = await client.call_tool("execute_readonly_sql", {
                "sql": "SELECT '<fixture>' AS label, 1 AS value",
            })
            rejected = await client.call_tool("create_chart_spec", {
                "query_id": unsafe.structured_content["query_id"], "chart_type": "bar",
                "x": "label", "y": "value",
            })
            assert rejected.is_error and rejected.meta["code"] == "insufficient_evidence"
        async with open_client(database) as client:
            missing = await client.call_tool("compute_statistics", {
                "query_id": complete, "operation": "describe", "columns": ["first"],
            })
            assert missing.is_error and missing.meta["code"] == "unknown_query"

    asyncio.run(check())


def test_inconsistent_tool_statistic_is_dropped(database, monkeypatch):
    original = agent_workflow._call_mcp

    async def modified(*args):
        result, error = await original(*args)
        if args[1] == "compute_statistics" and result is not None:
            result.rows[0].values[-1] = "987654321.1234"
        return result, error

    monkeypatch.setattr(agent_workflow, "_call_mcp", modified)
    model = _model([GOLD["G01"]], [{
        "query_index": 0, "statistics": {"operation": "describe", "columns": ["completed_orders"]}
    }])
    result = asyncio.run(Workflow(database).run("已完成订单数描述统计", model))
    assert result.status == "partial"
    assert not result.statistics
    assert [issue.code for issue in result.analysis_issues] == ["evidence_mismatch"]
    assert "987654321.1234" not in result.report_markdown
