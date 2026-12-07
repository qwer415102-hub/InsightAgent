from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

from insight_agent.mcp_server.contracts import Cell

Operation = Literal["mom", "yoy", "top_k", "group_sum", "describe"]
ChartType = Literal["bar", "line", "scatter"]
ColumnName = Annotated[str, Field(strict=True, pattern=r"^[a-zA-Z_][a-zA-Z_0-9]{0,63}$")]
QueryId = Annotated[str, Field(strict=True, pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")]
TopK = Annotated[int, Field(strict=True, ge=1, le=10)]


class StatisticRequest(BaseModel, extra="forbid"):
    operation: Operation
    columns: Annotated[list[ColumnName], Field(min_length=1, max_length=2)]
    k: TopK = 5


class ChartRequest(BaseModel, extra="forbid"):
    chart_type: ChartType
    x: ColumnName
    y: ColumnName


class AnalysisRequest(BaseModel, extra="forbid"):
    query_index: Annotated[int, Field(strict=True, ge=0, le=3)]
    statistics: StatisticRequest | None = None
    chart: ChartRequest | None = None

    @model_validator(mode="after")
    def require_operation(self):
        if self.statistics is None and self.chart is None:
            raise ValueError("Provide statistics or chart parameters.")
        return self


class StatisticRow(BaseModel, extra="forbid"):
    values: list[Cell]
    source_rows: list[int]


class StatisticsResult(BaseModel, extra="forbid"):
    query_id: QueryId
    operation: Operation
    columns: list[ColumnName]
    output_columns: list[str]
    rows: list[StatisticRow]


class ChartResult(BaseModel, extra="forbid"):
    query_id: QueryId
    chart_type: ChartType
    x: ColumnName
    y: ColumnName
    source_rows: list[int]
    figure: dict
