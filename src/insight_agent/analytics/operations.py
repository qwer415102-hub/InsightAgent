import re
from collections import defaultdict
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext

from insight_agent.analytics.contracts import (
    ChartRequest, ChartResult, StatisticRequest, StatisticRow, StatisticsResult,
)
from insight_agent.mcp_server.contracts import Cell, QueryFailure, QueryResponse

MAX_ANALYSIS_ROWS = 200
_NUMERIC = re.compile(r"(?:(?:U)?(?:TINY|SMALL|BIG|HUGE)?INT(?:EGER)?|FLOAT|DOUBLE|DECIMAL\(\d+,\d+\))$")
_LABEL = re.compile(r"[\w .,%()/+\-]{1,100}", re.UNICODE)


def _indices(result: QueryResponse, columns: list[str]) -> list[int]:
    if result.truncated or not result.rows:
        raise QueryFailure("insufficient_evidence")
    if len(result.rows) > MAX_ANALYSIS_ROWS:
        raise QueryFailure("analysis_limit")
    if len(set(columns)) != len(columns) or any(result.columns.count(name) != 1 for name in columns):
        raise QueryFailure("invalid_analysis_columns")
    return [result.columns.index(name) for name in columns]


def _numeric(result: QueryResponse, index: int) -> list[Decimal]:
    if not _NUMERIC.fullmatch(result.column_types[index]):
        raise QueryFailure("invalid_analysis_columns")
    try:
        values = [Decimal(str(row[index])) for row in result.rows]
    except InvalidOperation:
        raise QueryFailure("insufficient_evidence") from None
    if any(not value.is_finite() or abs(value) > Decimal("1e40") for value in values):
        raise QueryFailure("insufficient_evidence")
    return values


def _labels(result: QueryResponse, index: int) -> list[str | int]:
    values = [row[index] for row in result.rows]
    if any(not (type(value) is int or (isinstance(value, str) and _LABEL.fullmatch(value))) for value in values):
        raise QueryFailure("insufficient_evidence")
    return values


def _month_offsets(result: QueryResponse, index: int) -> list[int]:
    if result.column_types[index] != "DATE":
        raise QueryFailure("invalid_analysis_columns")
    try:
        values = [date.fromisoformat(row[index]) for row in result.rows]
    except (ValueError, TypeError):
        raise QueryFailure("insufficient_evidence") from None
    offsets = [value.year * 12 + value.month for value in values]
    if len(set(offsets)) != len(offsets) or any(value.day != 1 for value in values):
        raise QueryFailure("insufficient_evidence")
    return offsets


def _number(value: Decimal) -> str:
    return format(value, "f")


def _statistics_rows(
    result: QueryResponse, request: StatisticRequest, indices: list[int], values: list[Decimal]
) -> tuple[list[str], list[StatisticRow]]:
    measure = request.columns[-1]
    if request.operation == "describe":
        total = sum(values)
        return ["count", "minimum", "maximum", "sum", "mean"], [
            StatisticRow(
                values=[len(values), _number(min(values)), _number(max(values)), _number(total),
                        _number((total / len(values)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))],
                source_rows=list(range(len(values))),
            )
        ]
    dimension = request.columns[0]
    index = indices[0]
    if request.operation in {"mom", "yoy"}:
        offsets = _month_offsets(result, index)
        current = max(offsets)
        baseline = current - (1 if request.operation == "mom" else 12)
        if baseline not in offsets:
            raise QueryFailure("insufficient_evidence")
        previous_i, current_i = offsets.index(baseline), offsets.index(current)
        previous, recent = values[previous_i], values[current_i]
        if previous <= 0:
            raise QueryFailure("insufficient_evidence")
        rate = ((recent - previous) * 100 / previous).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return ["baseline_period", "current_period", "baseline_value", "current_value", "change_pct"], [
            StatisticRow(
                values=[result.rows[previous_i][index], result.rows[current_i][index],
                        _number(previous), _number(recent), _number(rate)],
                source_rows=[previous_i, current_i],
            )
        ]
    labels = _labels(result, index)
    if request.operation == "top_k":
        if len(set(labels)) != len(labels):
            raise QueryFailure("insufficient_evidence")
        ranked = sorted(range(len(values)), key=lambda index: (-values[index], index))
        return [dimension, measure], [
            StatisticRow(values=[labels[index], _number(values[index])], source_rows=[index])
            for index in ranked[: request.k]
        ]
    groups: dict[str | int, list[int]] = defaultdict(list)
    for row, label in enumerate(labels):
        groups[label].append(row)
    return [dimension, f"sum_{measure}"], [
        StatisticRow(values=[label, _number(sum(values[row] for row in rows))], source_rows=rows)
        for label, rows in groups.items()
    ]


def compute_statistics(result: QueryResponse, request: StatisticRequest) -> StatisticsResult:
    required_columns = 1 if request.operation == "describe" else 2
    if len(request.columns) != required_columns:
        raise QueryFailure("invalid_analysis_columns")
    indices = _indices(result, request.columns)
    with localcontext() as context:
        context.prec = 64
        columns, rows = _statistics_rows(result, request, indices, _numeric(result, indices[-1]))
    return StatisticsResult(
        query_id=result.query_id, operation=request.operation, columns=request.columns,
        output_columns=columns, rows=rows,
    )


def _plot_number(value: Decimal) -> int | float:
    if value == value.to_integral_value():
        if abs(value) > 2**53 - 1:
            raise QueryFailure("chart_precision")
        return int(value)
    converted = float(value)
    if Decimal(str(converted)) != value:
        raise QueryFailure("chart_precision")
    return converted


def create_chart_spec(result: QueryResponse, request: ChartRequest) -> ChartResult:
    from plotly import graph_objects as go

    x_index, y_index = _indices(result, [request.x, request.y])
    y_values = [_plot_number(value) for value in _numeric(result, y_index)]
    x_type = result.column_types[x_index]
    axis_type = "linear"
    if _NUMERIC.fullmatch(x_type):
        x_values: list[Cell] = [_plot_number(value) for value in _numeric(result, x_index)]
    elif request.chart_type == "scatter":
        raise QueryFailure("invalid_analysis_columns")
    elif x_type == "DATE":
        try:
            x_values = [date.fromisoformat(row[x_index]).isoformat() for row in result.rows]
        except (ValueError, TypeError):
            raise QueryFailure("insufficient_evidence") from None
        axis_type = "date"
    elif request.chart_type == "bar" and x_type == "VARCHAR":
        x_values = _labels(result, x_index)
        axis_type = "category"
    else:
        raise QueryFailure("invalid_analysis_columns")
    rows = list(range(len(x_values)))
    if request.chart_type in {"bar", "line"} and len(set(x_values)) != len(x_values):
        raise QueryFailure("insufficient_evidence")
    if request.chart_type == "line":
        if len(rows) < 2:
            raise QueryFailure("insufficient_evidence")
        rows.sort(key=x_values.__getitem__)
    x = [x_values[row] for row in rows]
    y = [y_values[row] for row in rows]
    trace = (
        go.Bar(x=x, y=y) if request.chart_type == "bar"
        else go.Scatter(x=x, y=y, mode="lines+markers" if request.chart_type == "line" else "markers")
    )
    figure = go.Figure(trace, layout={
        "xaxis": {"title": {"text": request.x}, "type": axis_type},
        "yaxis": {"title": {"text": request.y}},
    })
    figure.update_layout(template=None)
    return ChartResult(
        query_id=result.query_id, chart_type=request.chart_type, x=request.x, y=request.y,
        source_rows=rows, figure=figure.to_plotly_json(),
    )
