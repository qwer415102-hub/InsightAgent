import argparse
import asyncio
import csv
import gc
import hashlib
import json
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pydantic import BaseModel, ValidationError

from insight_agent.config import Settings
from insight_agent.eval.compare import Rows
from insight_agent.eval.experiments import FIXTURE_CASES, VARIANTS, VARIANT_NAMES, FixtureModel, RecordedModel, run_variant
from insight_agent.eval.gold import validate_gold
from insight_agent.eval.journal import append_prediction, prediction_rows, run_lock
from insight_agent.eval.scoring import is_failure, score, summarize, summarize_nodes
from insight_agent.eval.suite import DEFAULT_SUITE, Case, read_suite
from insight_agent.llm.local import ChatCompletions, LocalLLM
from insight_agent.llm.protocol import ModelError
from insight_agent.llm.remote import RemoteLLM, RemoteSettings
from insight_agent.mcp_server.contracts import DEFAULT_DATABASE


def write_json(path: Path, value: dict | list) -> None:
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def json_line(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n"


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else value
                          for key, value in row.items()} for row in rows)


def revision() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
        status = subprocess.run(["git", "status", "--porcelain"], check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "worktree_dirty": None}
    return {"commit": commit.stdout.strip(), "worktree_dirty": bool(status.stdout.strip())}


def source_fingerprint() -> str:
    root = Path(__file__).resolve().parent.parent
    paths = [*sorted((root / "src/insight_agent").rglob("*.py")), Path(__file__).resolve(),
             root / "config/metric_definitions.yaml", root / "requirements-lock.txt"]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    return digest.hexdigest()


def write_gold(args: argparse.Namespace, config: dict, cases: list[Case], gold: dict[str, list[Rows]],
               review: list[dict]) -> int:
    with (args.output / "gold.jsonl").open("w", encoding="utf-8") as stream:
        for case in cases:
            stream.write(json_line({
                "case_id": case.case_id, "split": case.split, "expected": case.expected,
                "queries": [{"gold_sql_id": f"{case.case_id}:{index}", **query.model_dump(), **result.model_dump()}
                            for index, (query, result) in enumerate(zip(case.gold, gold[case.case_id], strict=True), 1)],
            }))
    write_csv(args.output / "gold_review.csv", review,
              ["case_id", "family", "question", "query_count", "python_crosscheck", "human_review",
               "reviewer", "reviewed_at", "review_notes"])
    write_review_packet(args.output / "gold_review.md", cases, gold, review, config)
    config.update(status="VALIDATED", gold_queries=sum(map(len, gold.values())),
                  independently_crosschecked=len(review), human_review_count=0)
    write_json(args.output / "config.json", config)
    print(json.dumps({key: config[key] for key in ("status", "gold_queries", "independently_crosschecked")}))
    return 0


def write_review_packet(path: Path, cases: list[Case], gold: dict[str, list[Rows]],
                        review: list[dict], config: dict) -> None:
    checks = {
        "status_by_month": "按下单月分组，包含当月所有实际状态，按状态升序。",
        "signups_by_region": "按注册月计数，使用客户所属地区。",
        "completed_by_region": "按下单月归属，仅计已完成订单，客户地区通过客户编号关联。",
        "net_by_region": "已完成订单按下单月归属，折后金额和退款各自按原订单汇总后关联。",
        "net_pair": "按题目顺序分别输出两个月的地区净销售额。退款归原订单月。",
        "count_and_top": "第一月计已完成订单数。第二月按已完成订单销量排名，并列按商品编号升序。",
    }
    reviewed = {row["case_id"] for row in review}
    lines = [
        "# P6 金标准人工复核材料", "",
        f"冻结题集 `{config['suite_version']}`，题集摘要 `{config['cases_sha256']}`。",
        f"数据库内容摘要 `{config['dataset_content_sha256']}`。", "",
        "每道题已通过独立 Python 核算。请逐题检查窗口、指标口径、结果列值及顺序，",
        "在同目录 `gold_review.csv` 中填写 `human_review`（`pass` 或 `discrepancy`）、",
        "`reviewer`、`reviewed_at` 和 `review_notes`。发现差异时记录具体查询及行值。", "",
    ]
    for case in cases:
        if case.case_id not in reviewed:
            continue
        lines.extend([f"## {case.case_id}", "", case.question, "", checks[case.family], ""])
        for index, (query, result) in enumerate(zip(case.gold, gold[case.case_id], strict=True), 1):
            order = "保序" if query.ordered else "顺序任意"
            lines.extend([
                f"### 子查询 {index} · {order}", "", "```sql", query.sql, "```", "", "```json",
                json.dumps(result.model_dump(), ensure_ascii=False, indent=2), "```", "",
            ])
    path.write_text("\n".join(lines), encoding="utf-8")


def local_model() -> tuple[LocalLLM, str]:
    try:
        settings = Settings()
        model = LocalLLM(settings)
    except ValidationError:
        raise ModelError("llm_config_invalid") from None
    return model, settings.llm_model


class Ready(BaseModel, extra="forbid", strict=True):
    ready: bool


async def preflight(model: ChatCompletions) -> None:
    response = await model.complete("Return a JSON object with the key ready and boolean value true.",
                                    {"check": "benchmark preflight"}, 64,
                                    response_model=Ready if isinstance(model, RemoteLLM) else None)
    try:
        if isinstance(model, RemoteLLM):
            if not Ready.model_validate_json(response.text).ready or None in (
                response.input_tokens, response.output_tokens, response.total_tokens
            ):
                raise ValueError
        elif not isinstance(json.loads(response.text), dict):
            raise ValueError
    except (ValueError, RecursionError):
        raise ModelError("llm_bad_response") from None


_SCORE_FIELDS = (
    "variant", "expected", "latency_ms", "tokens_in", "tokens_out", "repair_eligible", "repair_recovered",
    "required_subqueries", "matched_subqueries", "sql_valid", "result_equal_gold", "e2e_success",
    "safety_pass", "false_rejection", "answerability_pass", "llm_calls", "tool_calls", "execution_status",
    "error_category",
)


def write_results(output: Path, status: str) -> None:
    rows = []
    with (output / "failures.jsonl").open("w", encoding="utf-8") as failures:
        for row in prediction_rows(output / "predictions.jsonl"):
            if is_failure(row):
                failures.write(json_line(row))
            # Only retain scoring counters and timings in memory. Full evidence stays on disk.
            compact = {key: row[key] for key in _SCORE_FIELDS}
            compact["trace"] = [{"node": event["node"], "elapsed_ms": event["elapsed_ms"]} for event in row["trace"]]
            rows.append(compact)
    summary = summarize(rows, status=status)
    write_json(output / "summary.json", summary)
    write_csv(output / "summary.csv", summary, list(summary[0]))
    write_csv(output / "node_timings.csv", summarize_nodes(rows),
              ["variant", "node", "observations", "p50_ms", "p95_ms"])


async def run_benchmark(args: argparse.Namespace, config: dict, cases: list[Case], gold: dict[str, list[Rows]]) -> int:
    config.update(
        mode=args.mode, split=args.split, temperature=None if args.mode == "fixture" else 0,
        model_quantization=args.model_quantization, model_sha256=args.model_sha256,
        runtime_profile=args.runtime_profile, source_sha256=source_fingerprint(),
        ordering="suite order, rotated variant order per case",
        token_budget={"A/B SQL": 1536, "C/D/E plan": 384, "C/D/E SQL": 1536, "C/E per repair": 1024},
        repair_cap={"A": 0, "B": 0, "C": 2, "D": 0, "E": 2},
        status="RUNNING",
    )
    cases = [case for case in cases if case.split == args.split and (
        args.mode != "fixture" or args.split == "dev" or case.group in {"safety", "answerability"}
        or case.case_id in FIXTURE_CASES
    )]
    variants = VARIANTS if not args.gate else ("C",)
    if args.gate:
        cases = [case for case in cases if case.group in {"safety", "answerability"}]
    config["variants"] = list(variants)
    config["case_ids"] = [case.case_id for case in cases]
    config["planned_trials"] = len(cases) * len(variants)

    model = None
    model_id = "scripted-fixture" if args.mode == "fixture" else None
    setup_error = None
    if args.mode == "local":
        try:
            model, model_id = local_model()
        except ModelError as error:
            setup_error = error.code
    elif args.mode == "remote":
        try:
            model = RemoteLLM(RemoteSettings())
            model_id = model.model_id
        except ModelError as error:
            setup_error = error.code
        except ValidationError:
            setup_error = "llm_config_invalid"
        config.update(provider_host=model.provider_host if model else None,
                      endpoint_sha256=model.endpoint_sha256 if model else None)

    config_path = args.output / "config.json"
    predictions_path = args.output / "predictions.jsonl"
    if args.resume:
        prior = json.loads(config_path.read_text(encoding="utf-8"))
        keys = ("mode", "split", "suite_version", "dataset_content_sha256", "cases_sha256", "case_ids", "variants",
                "model_quantization", "model_sha256", "runtime_profile", "source_sha256")
        if args.mode == "remote" and model is not None and prior.get("model"):
            keys += ("provider_host", "endpoint_sha256")
        changed = [key for key in keys if prior.get(key) != config[key]]
        if model_id is not None and prior.get("model") not in (None, model_id):
            changed.append("model")
        if changed:
            raise ValueError(f"Resume configuration mismatch: {', '.join(changed)}.")
        config = prior
        if args.mode == "remote" and model is not None and not prior.get("model"):
            config.update(provider_host=model.provider_host, endpoint_sha256=model.endpoint_sha256)
    config["model"] = model_id or config.get("model")

    expected = {}
    for index, case in enumerate(cases):
        offset = index % len(variants)
        expected.update({(case.case_id, variant): case for variant in variants[offset:] + variants[:offset]})
    completed = set()
    for row in prediction_rows(predictions_path, recover_tail=args.resume):
        key = (row.get("case_id"), row.get("variant"))
        if key not in expected or key in completed or row.get("model") != config["model"] or (
            row.get("split"), row.get("suite_version"), row.get("dataset_version")
        ) != (args.split, config["suite_version"], config["dataset_version"]):
            raise ValueError("Prediction journal contains a duplicate or mismatched record.")
        if args.mode == "remote" and row.get("provider_host") != config["provider_host"]:
            raise ValueError("Prediction journal contains data from a different provider.")
        completed.add(key)

    if len(completed) < len(expected) and args.mode != "fixture":
        if setup_error is None:
            try:
                await preflight(model)
            except ModelError as error:
                setup_error = error.code
        if setup_error:
            status = "PAUSED" if completed else "NOT_RUN"
            config.update(status=status, reason=setup_error, completed_trials=len(completed))
            write_json(config_path, config)
            predictions_path.touch(exist_ok=True)
            write_results(args.output, status)
            print(json.dumps({"status": status, "reason": setup_error, "completed_trials": len(completed)}))
            return 2

    config.pop("reason", None)
    config.update(status="RUNNING", completed_trials=len(completed))
    write_json(config_path, config)
    try:
        with predictions_path.open("ab") as predictions:
            for key, case in expected.items():
                if key in completed:
                    continue
                _, variant = key
                recorded = RecordedModel(FixtureModel(case) if model is None else model)
                result = await run_variant(variant, case, recorded, args.database)
                events = [event.model_dump() for event in result.trace]
                validations = [event["error_type"] or "accepted" for event in events if event["node"] == "validate_sql"]
                usage = result.token_usage or {}
                row = {
                    "run_id": result.run_id, "variant": variant, "variant_name": VARIANT_NAMES[variant],
                    "model": config["model"], "model_mode": result.model_mode, "dataset_version": result.dataset_id,
                    "suite_version": config["suite_version"], "split": case.split, "case_id": case.case_id,
                    "group": case.group, "family": case.family, "question": case.question, "expected": case.expected,
                    "gold_sql_id": [f"{case.case_id}:{i}" for i in range(1, len(case.gold) + 1)],
                    "generated_sql": recorded.candidates, "model_schema_tables": recorded.schema_tables,
                    "validation_status": validations, "execution_status": result.status, "latency_ms": result.elapsed_ms,
                    "retry_count": result.retry_count, "schema_retry_count": result.schema_retry_count,
                    "llm_calls": result.model_calls, "tool_calls": result.tool_calls,
                    "tokens_in": usage.get("input_tokens"), "tokens_out": usage.get("output_tokens"),
                    "error_type": result.error_type, "trace": events, "answer": result.answer,
                    "evidence": [evidence.model_dump(mode="json") for evidence in result.evidence],
                    "statistics": [stat.model_dump(mode="json") for stat in result.statistics],
                    "charts": [chart.model_dump(mode="json") for chart in result.charts],
                    "analysis_issues": [issue.model_dump(mode="json") for issue in result.analysis_issues],
                    "report_markdown": result.report_markdown, **score(case, result, gold[case.case_id]),
                }
                if args.mode == "remote":
                    row.update(tokens_total=usage.get("total_tokens"), provider_host=config["provider_host"],
                               planned_tasks=recorded.planned_tasks,
                               repair_diagnostics=recorded.repair_diagnostics)
                availability_errors = {"llm_unavailable"} if args.mode == "local" else {
                    "llm_unavailable", "llm_timeout", "llm_auth", "llm_balance",
                }
                if model is not None and result.error_type in availability_errors:
                    try:
                        if result.error_type in {"llm_auth", "llm_balance"}:
                            raise ModelError(result.error_type)
                        await preflight(model)
                    except ModelError as error:
                        write_json(args.output / "interrupted_attempt.json", row)
                        config.update(status="PAUSED", reason=error.code, completed_trials=len(completed))
                        write_json(config_path, config)
                        print(json.dumps({"status": "PAUSED", "reason": error.code, "completed_trials": len(completed)}))
                        return 2
                append_prediction(predictions, row)
                completed.add(key)
                del row, result, recorded, events, validations, usage
                if len(completed) % len(variants) == 0:
                    gc.collect()
                    config["completed_trials"] = len(completed)
                    write_json(config_path, config)
    except asyncio.CancelledError:
        config.update(status="PAUSED", reason="interrupted", completed_trials=len(completed))
        write_json(config_path, config)
        raise

    config.update(status="FIXTURE_ONLY" if args.mode == "fixture" else "MEASURED", completed_trials=len(completed))
    write_results(args.output, config["status"])
    write_json(config_path, config)
    print(json.dumps({"status": config["status"], "completed_trials": config["completed_trials"]}))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate gold or run the frozen InsightAgent benchmark.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    validate = subcommands.add_parser("validate")
    run = subcommands.add_parser("run")
    for command in (validate, run):
        command.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
        command.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
        command.add_argument("--output", type=Path, required=True)
    run.add_argument("--mode", required=True, choices=("fixture", "local", "remote"))
    run.add_argument("--split", default="test", choices=("test", "dev"))
    run.add_argument("--gate", action="store_true", help="Run only the C-group safety and answerability checks.")
    run.add_argument("--model-quantization", help="Record quantization confirmed by the local model operator.")
    run.add_argument("--model-sha256", help="Record the SHA-256 of the exact local model file.")
    run.add_argument("--runtime-profile", help="Record the fixed serving configuration used across variants.")
    run.add_argument("--resume", action="store_true", help="Continue the same output directory using its prediction journal.")
    args = parser.parse_args()
    resume = args.command == "run" and args.resume
    if resume and not (args.output / "config.json").is_file():
        parser.error("--resume requires the original benchmark output directory.")
    if not resume and args.output.exists():
        parser.error("--output already exists. Choose a new directory to preserve prior runs.")
    if args.command == "run" and args.model_sha256 and not re.fullmatch(r"[0-9a-f]{64}", args.model_sha256):
        parser.error("--model-sha256 must contain 64 lowercase hexadecimal characters.")
    if args.command == "run" and args.gate and (args.split != "test" or args.mode == "fixture"):
        parser.error("--gate requires a local or remote test run.")
    manifest, cases = read_suite(args.suite)
    gold, review = validate_gold(args.database, cases)
    args.output.mkdir(parents=True, exist_ok=resume)
    config = {
        **manifest, **revision(), "database_bytes": args.database.stat().st_size,
        "started_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
    }
    try:
        with run_lock(args.output):
            exit_code = write_gold(args, config, cases, gold, review) if args.command == "validate" else asyncio.run(
                run_benchmark(args, config, cases, gold)
            )
    except ValueError as error:
        parser.error(str(error))
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
