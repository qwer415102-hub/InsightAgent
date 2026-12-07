import re
from collections.abc import Iterable
from typing import TYPE_CHECKING

from insight_agent.analytics.contracts import ChartResult, StatisticsResult
from insight_agent.database.catalog import get_catalog

if TYPE_CHECKING:
    from insight_agent.agent.state import AnalysisIssue, Evidence

_LABELS = {
    "mom": "环比",
    "yoy": "同比",
    "top_k": "排名",
    "group_sum": "分组汇总",
    "describe": "描述统计",
    "bar": "柱状图",
    "line": "折线图",
    "scatter": "散点图",
}
_METHODS = {
    "mom": "最新可见月与上月比较，变化率按百分比保留两位小数。",
    "yoy": "最新可见月与上年同月比较，变化率按百分比保留两位小数。",
    "top_k": "在 SQL 返回集合内按数值降序排列，同值沿用原始行顺序。",
    "group_sum": "在 SQL 返回集合内按维度求和。",
    "describe": "均值按有效输入行计算，保留四位小数。",
}
_ISSUES = {
    "insufficient_evidence": "结果为空、已截断，或缺少可用值、匹配基期或唯一维度。",
    "analysis_limit": "输入行数超出统计或图表容量。",
    "invalid_analysis_columns": "所选字段缺失，或字段类型与分析要求不符。",
    "chart_precision": "图表数值转换会损失原始精度。",
    "evidence_mismatch": "派生结果未能与原始查询证据对齐。",
}
_METRIC_ALIASES = {"return_rate": "category_return_rate"}
_METRIC_COMPONENTS = {
    "net_sales": {"gross_sales", "refund_total"},
    "aov": {"completed_orders", "net_sales", "gross_sales", "refund_total"},
}
_FIELDS = {
    "baseline_period": "基期月份",
    "current_period": "本期月份",
    "baseline_value": "基期值",
    "current_value": "本期值",
    "change_pct": "变化率（%）",
    "count": "原始行数",
    "minimum": "最小值",
    "maximum": "最大值",
    "sum": "合计",
    "mean": "均值",
    "region": "地区",
    "category": "品类",
    "channel": "渠道",
    "product_id": "商品编号",
}


def _row_numbers(indices: list[int]) -> str:
    if len(indices) > 2 and indices == list(range(indices[0], indices[-1] + 1)):
        return f"{indices[0] + 1}–{indices[-1] + 1}"
    return "、".join(str(index + 1) for index in indices)


def _cell(value: object) -> str:
    return str(value).replace("_", r"\_")


def render_report(
    answer: str,
    evidence: list["Evidence"],
    statistics: Iterable[StatisticsResult],
    charts: Iterable[ChartResult],
    issues: list["AnalysisIssue"],
) -> str:
    catalog = get_catalog()
    lines = [
        "# 合成电商数据分析报告",
        "",
        f"数据集 `{catalog.dataset.dataset_version}`，时间覆盖 {catalog.dataset.covered_from} 至 {catalog.dataset.as_of_date}。",
        "",
        answer,
    ]
    for statistic in statistics:
        lines.extend(["", f"## {_LABELS[statistic.operation]}", "", _METHODS[statistic.operation], ""])
        fields = [_FIELDS.get(name, name) for name in statistic.output_columns] + ["证据原始行"]
        lines.extend(["| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"])
        for row in statistic.rows[:10]:
            reference = f"`{statistic.query_id}` 第 {_row_numbers(row.source_rows)} 行"
            lines.append("| " + " | ".join([*map(_cell, row.values), reference]) + " |")
        if len(statistic.rows) > 10:
            lines.append("报告展示前 10 行，完整统计见结构化结果。")
    if charts:
        lines.extend(["", "## 图表", ""])
        for chart in charts:
            lines.append(
                f"- {_LABELS[chart.chart_type]} `{chart.x}` × `{chart.y}`。"
                f"证据 `{chart.query_id}` 第 {_row_numbers(chart.source_rows)} 行。"
            )
    if issues:
        lines.extend(["", "## 证据不足", ""])
        for issue in issues:
            detail = _ISSUES.get(issue.code, "分析工具未返回可核对的结果。")
            lines.append(f"- 证据 `{issue.query_id}` 的{('统计' if issue.kind == 'statistics' else '图表')}未采用。{detail}")
    if evidence:
        lines.extend(["", "## SQL 证据", ""])
        for entry in evidence:
            result = entry.result
            refs = ", ".join(result.tables) or "常量查询"
            lines.extend([f"### `{result.query_id}`", "", f"来源表 {refs}。原始行按 SQL 返回顺序编号。", ""])
            metric_names = {_METRIC_ALIASES.get(column, column) for column in result.columns}
            for measure in tuple(metric_names):
                metric_names.update(_METRIC_COMPONENTS.get(measure, ()))
            for metric in catalog.metrics:
                if metric.name in metric_names:
                    lines.append(
                        f"- 目录口径「{metric.title}」{metric.definition}"
                        f"单位 `{metric.unit}`，时间字段 `{metric.time_basis}`。"
                    )
            fence_length = max(3, 1 + max((len(match) for match in re.findall(r"~+", entry.sql)), default=0))
            fence = "~" * fence_length
            lines.extend(["", f"{fence}sql", entry.sql, fence, ""])
    if statistics or charts:
        lines.extend(["", "以上为合成数据的描述性结果。图表与比较覆盖所附 SQL 的返回集合。因果判断需要额外的设计和证据。"])
    return "\n".join(lines).rstrip() + "\n"
