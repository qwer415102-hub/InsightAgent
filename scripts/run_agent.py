import argparse
import asyncio
import json
from pathlib import Path

from pydantic import ValidationError

from insight_agent.agent.demo import ANALYSIS_QUESTION, DEMO_QUESTION, demo_model
from insight_agent.agent.workflow import Workflow
from insight_agent.config import Settings
from insight_agent.llm.local import LocalLLM
from insight_agent.llm.protocol import ModelError
from insight_agent.mcp_server.contracts import DEFAULT_DATABASE

async def run(args: argparse.Namespace) -> int:
    if args.mode == "fake":
        model = demo_model(args.question)
    else:
        try:
            model = LocalLLM(Settings())
        except ValidationError:
            raise ModelError("llm_config_invalid") from None
    if not args.database.is_file():
        raise ModelError("database_unavailable")
    result = await Workflow(args.database).run(args.question, model)
    if args.trace:
        result.write_trace(args.trace)
    if args.export_report:
        from plotly.io import write_html

        output = Path("artifacts") / "p4" / result.run_id
        output.mkdir(parents=True, exist_ok=False)
        (output / "report.md").write_text(result.report_markdown, encoding="utf-8")
        for index, chart in enumerate(result.charts, 1):
            (output / f"chart-{index}.plotly.json").write_text(
                json.dumps(chart.figure, ensure_ascii=False), encoding="utf-8"
            )
            write_html(chart.figure, output / f"chart-{index}.html", include_plotlyjs=True)
    print(result.model_dump_json(indent=2))
    return int(result.status in {"failed", "refused"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one InsightAgent analysis question.")
    parser.add_argument("--mode", choices=("fake", "local"), default="fake")
    parser.add_argument("--question")
    parser.add_argument("--analysis-demo", action="store_true", help="Choose the monthly analysis fixture.")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--export-report", action="store_true")
    args = parser.parse_args()
    if args.question is None:
        args.question = ANALYSIS_QUESTION if args.analysis_demo else DEMO_QUESTION
    try:
        exit_code = asyncio.run(run(args))
    except ModelError as error:
        print(json.dumps({"status": "unavailable", "error_type": error.code}))
        exit_code = 2
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
