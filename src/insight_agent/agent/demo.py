import json

from insight_agent.llm.fake import FakeLLM
from insight_agent.llm.protocol import ModelError

DEMO_QUESTION = "全期已完成订单数是多少？"
ANALYSIS_QUESTION = "最近六个月已完成订单数的走势和环比是多少？"
REPAIR_QUESTION = "按月统计最近六个月的已完成订单数，再计算环比。"
FAILURE_QUESTION = "按订单表中未收录的配送耗时统计平均值。"
ANALYSIS_SQL = """
WITH anchor AS (SELECT MAX(ordered_at) AS as_of FROM orders)
SELECT CAST(DATE_TRUNC('month', ordered_at) AS DATE) AS month, COUNT(*) AS completed_orders
FROM orders CROSS JOIN anchor
WHERE status = 'completed'
  AND ordered_at BETWEEN DATE_TRUNC('month', as_of) - INTERVAL '5 months' AND as_of
GROUP BY 1 ORDER BY 1
"""


def demo_model(question: str) -> FakeLLM:
    repairs = []
    if question in {ANALYSIS_QUESTION, REPAIR_QUESTION}:
        sql = ANALYSIS_SQL
        if question == REPAIR_QUESTION:
            sql = sql.replace("COUNT(*)", "COUNT(demo_missing_order_id)")
            repairs = [ANALYSIS_SQL]
        draft = {"queries": [sql], "analyses": [{
            "query_index": 0,
            "statistics": {"operation": "mom", "columns": ["month", "completed_orders"]},
            "chart": {"chart_type": "line", "x": "month", "y": "completed_orders"},
        }]}
        task = "统计月度已完成订单数和环比"
    elif question == DEMO_QUESTION:
        draft = {"queries": ["SELECT COUNT(*) AS completed_orders FROM orders WHERE status = 'completed'"]}
        task = "统计已完成订单数"
    elif question == FAILURE_QUESTION:
        draft = {"queries": ["SELECT AVG(delivery_duration) FROM orders"]}
        repairs = ["SELECT AVG(delivery_minutes) FROM orders", "SELECT AVG(shipping_minutes) FROM orders"]
        task = "统计订单配送耗时"
    else:
        raise ModelError("fake_question_unsupported")
    return FakeLLM([
        json.dumps({"decision": "query", "tasks": [task]}),
        json.dumps(draft),
        *(json.dumps({"sql": sql}) for sql in repairs),
    ])
