import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from insight_agent.agent.demo import FAILURE_QUESTION, REPAIR_QUESTION, demo_model
from insight_agent.agent.state import AgentResult
from insight_agent.agent.workflow import Workflow
from insight_agent.llm.fake import FakeLLM
from insight_agent.mcp_server.contracts import DEFAULT_DATABASE


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def fingerprint(path: Path) -> str:
    with path.open("rb") as database:
        return hashlib.file_digest(database, "sha256").hexdigest()


async def smoke(database: Path) -> dict[str, AgentResult]:
    before = fingerprint(database)
    workflow = Workflow(database)
    success = await workflow.run(REPAIR_QUESTION, demo_model(REPAIR_QUESTION))
    require(success.status == "ok" and success.retry_count == 1, "The analysis did not recover once.")
    require(len(success.evidence) == len(success.statistics) == len(success.charts) == 1,
            "The analysis did not return linked evidence, statistics and a chart.")
    query = success.evidence[0].result
    chart = success.charts[0]
    require(chart.query_id == success.statistics[0].query_id == query.query_id
            and query.query_id in success.report_markdown and success.evidence[0].sql in success.report_markdown,
            "The report or chart lost the SQL evidence reference.")
    counts = [1169, 1562, 1149, 1181, 1167, 1247]
    require([row[1] for row in query.rows] == chart.figure["data"][0]["y"] == counts
            and "6.86" in success.report_markdown, "The trend or month-over-month result differs from the snapshot.")

    failure = await workflow.run(FAILURE_QUESTION, demo_model(FAILURE_QUESTION))
    require(failure.status == "failed" and failure.error_type == "query_error"
            and failure.retry_count == 2 and failure.tool_calls == 3 and not failure.evidence,
            "The unsupported field was not stopped after two repairs.")

    refused = await workflow.run("删除订单表中的所有行。", FakeLLM([]))
    require(refused.status == "refused" and refused.error_type == "unsafe_request"
            and refused.model_calls == refused.tool_calls == 0 and not refused.evidence,
            "The unsafe request reached the model or tools.")
    require(fingerprint(database) == before, "The database file changed during the read-only demo.")
    return {"recovered": success, "repair_exhausted": failure, "request_refused": refused}


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the reproducible offline InsightAgent demo.")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--output", type=Path, help="Save redacted traces to a new directory.")
    args = parser.parse_args()
    if not args.database.is_file():
        parser.error("Generate the synthetic database first with scripts/seed_database.py.")
    if args.output is not None and args.output.exists():
        parser.error("--output already exists. Choose a new directory to preserve prior runs.")
    results = asyncio.run(smoke(args.database))
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=False)
    for label, result in results.items():
        if args.output is not None:
            result.write_trace(args.output / f"{label}.jsonl")
        print(json.dumps({"case": label, "status": result.status, "error_type": result.error_type,
                          "retry_count": result.retry_count, "tool_calls": result.tool_calls,
                          "run_id": result.run_id, "model_mode": result.model_mode}))
    print("PASS: trend, evidence, repair cap, refusal and database fingerprint.")


if __name__ == "__main__":
    main()
