import json
import operator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field, model_validator

from insight_agent.analytics.contracts import AnalysisRequest, ChartResult, QueryId, StatisticsResult
from insight_agent.database.sql_policy import ApprovedQuery
from insight_agent.llm.protocol import Completion, Model
from insight_agent.mcp_client.session import TaskSession
from insight_agent.mcp_server.contracts import QueryResponse, SQLText

MAX_QUERIES = 4
MAX_REPAIRS = 2
MAX_ROWS_PER_QUERY = 100
TASK_SECONDS = 65
Task = Annotated[str, Field(min_length=1, max_length=160)]
Status = Literal["ok", "partial", "empty", "failed", "refused", "clarify"]


class Plan(BaseModel, extra="forbid", strict=True):
    decision: Literal["query", "clarify", "refuse"]
    tasks: list[Task] = Field(max_length=MAX_QUERIES)

    @model_validator(mode="after")
    def validate_tasks(self):
        if (self.decision == "query") != bool(self.tasks):
            raise ValueError("Only a query plan may contain tasks, and it needs at least one.")
        return self


class Draft(BaseModel, extra="forbid", strict=True):
    queries: list[SQLText] = Field(min_length=1, max_length=MAX_QUERIES)
    analyses: list[AnalysisRequest] = Field(default_factory=list, max_length=MAX_QUERIES)

    @model_validator(mode="after")
    def valid_query_references(self):
        indices = {request.query_index for request in self.analyses}
        if len(indices) != len(self.analyses) or any(index >= len(self.queries) for index in indices):
            raise ValueError("Analysis references must identify distinct planned queries.")
        return self


class Repair(BaseModel, extra="forbid", strict=True):
    sql: SQLText


class TraceEvent(BaseModel):
    node: str
    elapsed_ms: float
    query_index: int
    retry_count: int
    schema_retry_count: int = 0
    model_calls: int
    tool_calls: int
    error_type: str | None


class Evidence(BaseModel):
    sql: str
    result: QueryResponse


class AnalysisIssue(BaseModel):
    query_id: QueryId
    kind: Literal["statistics", "chart"]
    code: str


class AgentResult(BaseModel):
    run_id: str
    dataset_id: str
    model_mode: str
    status: Status
    answer: str
    evidence: list[Evidence]
    trace: list[TraceEvent]
    error_type: str | None
    retry_count: int
    schema_retry_count: int = 0
    model_calls: int
    tool_calls: int
    token_usage: dict[str, int | None] | None
    elapsed_ms: float
    statistics: list[StatisticsResult] = Field(default_factory=list)
    charts: list[ChartResult] = Field(default_factory=list)
    analysis_issues: list[AnalysisIssue] = Field(default_factory=list)
    report_markdown: str = ""

    def write_trace(self, path: Path) -> None:
        """Write node and result metadata. Keep prompts, SQL and returned rows in the live response."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            for event in self.trace:
                stream.write(json.dumps({"run_id": self.run_id, "event": "node", **event.model_dump()}) + "\n")
            summary = self.model_dump(exclude={"trace", "evidence", "answer", "statistics", "charts", "report_markdown"})
            summary["query_ids"] = [evidence.result.query_id for evidence in self.evidence]
            stream.write(json.dumps({"event": "summary", **summary}) + "\n")


class AgentState(TypedDict, total=False):
    run_id: str
    dataset_id: str
    intent: str
    schema_context: dict
    plan: dict
    query_index: int
    retry_count: int
    validation_result: str
    execution_results: list[dict]
    error_type: str | None
    can_repair: bool
    model_calls: int
    tool_calls: int
    token_usage: dict[str, int | None] | None
    timings: Annotated[list[dict], operator.add]
    status: Status
    final_answer: str


@dataclass
class RunContext:
    question: str
    model: Model
    session: TaskSession
    retrieve_schema: bool = True
    max_repairs: int = MAX_REPAIRS
    plan: Plan | None = None
    candidates: list[str] = field(default_factory=list)
    approved: ApprovedQuery | None = None
    evidence: list[Evidence] = field(default_factory=list)
    completions: list[Completion | None] = field(default_factory=list)
    tool_calls: int = 0
    repairs_started: int = 0
    schema_retries: int = 0
    sql_error_detail: str | None = None
    failed_sql: list[dict[str, str | int]] = field(default_factory=list)
    analyses: list[AnalysisRequest] = field(default_factory=list)
    statistics: dict[int, StatisticsResult] = field(default_factory=dict)
    charts: dict[int, ChartResult] = field(default_factory=dict)
    analysis_issues: list[AnalysisIssue] = field(default_factory=list)
    report_markdown: str = ""

    def token_usage(self) -> dict[str, int | None] | None:
        tokens = {}
        for kind in ("input_tokens", "output_tokens", "total_tokens"):
            values = [getattr(response, kind, None) for response in self.completions]
            tokens[kind] = sum(value for value in values if value is not None) if (
                values and None not in values
            ) else None
        return tokens if any(value is not None for value in tokens.values()) else None
