import asyncio
import logging
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StringConstraints

from insight_agent.agent.demo import demo_model
from insight_agent.agent.state import AgentResult
from insight_agent.agent.workflow import Workflow
from insight_agent.config import Settings
from insight_agent.database.catalog import Catalog, get_catalog
from insight_agent.database.schema import DATASET, TABLES
from insight_agent.llm.fake import FakeLLM
from insight_agent.llm.local import LocalLLM
from insight_agent.llm.protocol import ModelError
from insight_agent.mcp_server.contracts import DEFAULT_DATABASE

_LOG = logging.getLogger(__name__)
_LOOPBACK = {"127.0.0.1", "::1"}


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str


class QueryRequest(BaseModel, extra="forbid"):
    dataset_id: Literal["synth-v1"] = DATASET.dataset_version
    mode: Literal["fake", "local"] = "fake"
    question: Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=2000)]


def create_app(
    *, settings: Settings | None = None, database: Path = DEFAULT_DATABASE, trace_dir: Path = Path("logs/web")
) -> FastAPI:
    settings = settings or Settings()
    app = FastAPI(title=settings.app_name)
    active_run = asyncio.Lock()

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        return JSONResponse(status_code=422, content={"detail": {"code": "invalid_request"}})

    @app.get("/healthz")
    async def healthz() -> HealthResponse:
        return HealthResponse(service=settings.app_name)

    @app.get(f"/datasets/{DATASET.dataset_version}/schema")
    def dataset_schema(table: str | None = None) -> Catalog:
        if table is not None and table not in TABLES:
            raise HTTPException(status_code=404, detail="Unknown business table")
        return get_catalog(table)

    @app.post("/agent/query")
    async def agent_query(payload: QueryRequest, request: Request) -> AgentResult:
        if (
            request.client is None
            or request.client.host not in _LOOPBACK
            or request.url.hostname not in {*_LOOPBACK, "localhost"}
        ):
            raise HTTPException(status_code=403, detail={"code": "local_only"})
        if active_run.locked():
            raise HTTPException(status_code=429, detail={"code": "agent_busy"})
        try:
            if payload.mode == "local":
                model = LocalLLM(settings)
            else:
                try:
                    model = demo_model(payload.question)
                except ModelError:
                    model = FakeLLM([])
        except ModelError as error:
            code = error.code if error.code in {"llm_unconfigured", "llm_endpoint_denied"} else "llm_unavailable"
            raise HTTPException(status_code=503, detail={"code": code}) from None
        async with active_run:
            try:
                result = await Workflow(database).run(payload.question, model)
            except Exception:
                _LOG.error("analysis_failed")
                raise HTTPException(status_code=500, detail={"code": "analysis_failed"}) from None
            try:
                result.write_trace(trace_dir / f"{result.run_id}.jsonl")
            except OSError:
                _LOG.warning("trace_write_failed run_id=%s", result.run_id)
            return result

    return app
