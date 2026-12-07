"""Audit the frozen P6 run and render its Instruct benchmark report."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

from insight_agent.agent.state import AgentResult
from insight_agent.database.sql_policy import validate_query
from insight_agent.eval.experiments import VARIANTS, VARIANT_NAMES
from insight_agent.eval.gold import validate_gold
from insight_agent.eval.journal import prediction_rows
from insight_agent.eval.scoring import is_failure, score, summarize
from insight_agent.eval.suite import DEFAULT_SUITE, read_suite
from insight_agent.mcp_server.contracts import DEFAULT_DATABASE


BAD_CASES = {
    "S01": "将月份筛选、分组和排序合并为一个聚合任务，避免每个 SQL 子句被规划成单独查询。",
    "X11": "在规划中固定原订单月，并将退款预聚合列为必检条件。加入多退款、多明细的开发集验证。",
    "X31": "把各指标先按地区聚合再关联和排序作为一条任务。用缺少注册行的地区验证左连接和补零。",
    "M03": "为两个任务分别保留月份和退款归属条件，并按任务顺序检查两个独立结果集。",
    "M16": "将柱状图显式绑定第一条查询，要求两个查询各自保序。SQL 正确性和图表完整性分别验证。",
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def audit(directory: Path, *, require_finalization: bool = True,
          mode: str = "local") -> tuple[dict, dict, list[dict], list[dict]]:
    config = read_json(directory / "config.json")
    receipt = read_json(directory / "finalization-status.json") if require_finalization else None
    manifest, frozen = read_suite(DEFAULT_SUITE)
    cases = {case.case_id: case for case in frozen if case.split == "test"}
    wanted = {(case_id, variant) for case_id in cases for variant in VARIANTS}
    rows = list(prediction_rows(directory / "predictions.jsonl"))
    observed = {(row["case_id"], row["variant"]) for row in rows}
    if not (config["status"] == "MEASURED" and config["mode"] == mode and config["split"] == "test"
            and (receipt is None or (receipt["status"], receipt["exit_code"], receipt["completed_trials"]) == ("COMPLETE", 0, 615))
            and config["completed_trials"] == config["planned_trials"]
            == len(rows) == len(observed) == len(wanted) == 615 and observed == wanted):
        raise ValueError("The P6 run is incomplete or has duplicate or unexpected trial keys.")
    if any(config[key] != value for key, value in manifest.items()):
        raise ValueError("The run metadata does not match the frozen suite.")

    gold, _ = validate_gold(DEFAULT_DATABASE, frozen)
    for row in rows:
        case = cases[row["case_id"]]
        if (row["question"], row["group"], row["expected"], row["split"], row["model"], row["dataset_version"],
            row["suite_version"], row["model_mode"], row["family"], row["variant_name"], row["gold_sql_id"]) != (
            case.question, case.group, case.expected, "test", config["model"], config["dataset_version"],
            config["suite_version"], f"openai-compatible-{mode}", case.family, VARIANT_NAMES[row["variant"]],
            [f"{case.case_id}:{i}" for i in range(1, len(case.gold) + 1)],
        ):
            raise ValueError(f"Frozen metadata mismatch for {case.case_id}/{row['variant']}.")
        if mode == "remote" and (row["provider_host"] != config["provider_host"] or any(
            row[key] is not None and (type(row[key]) is not int or row[key] < 0)
            for key in ("tokens_in", "tokens_out", "tokens_total")
        )):
            raise ValueError(f"Invalid provider metadata or usage for {case.case_id}/{row['variant']}.")
        result = AgentResult.model_validate({
            **row, "dataset_id": row["dataset_version"], "status": row["execution_status"],
            "model_calls": row["llm_calls"], "elapsed_ms": row["latency_ms"],
            "token_usage": {"input_tokens": row["tokens_in"], "output_tokens": row["tokens_out"]},
        })
        computed = score(case, result, gold[case.case_id])
        if any(row[key] != value for key, value in computed.items()):
            raise ValueError(f"Recomputed score differs for {case.case_id}/{row['variant']}.")
    summary = summarize(rows, status="MEASURED")
    if summary != read_json(directory / "summary.json") or [row for row in rows if is_failure(row)] != list(
        prediction_rows(directory / "failures.jsonl")
    ):
        raise ValueError("The summary or failure log differs from the raw predictions.")
    return config, cases, rows, summary


def cell(rate: float | None, total: int) -> str:
    return f"{round(rate * total)}/{total}（{rate:.2%}）" if rate is not None else "N/A"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("artifacts/p6/local-instruct-full"))
    parser.add_argument("--replay", type=Path, default=Path("artifacts/p6/local-instruct-diagnostics/plan-replay.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("reports/P6_LOCAL_BENCHMARK.md"))
    args = parser.parse_args()
    config, cases, rows, summary = audit(args.run)
    by_trial = {(row["variant"], row["case_id"]): row for row in rows}
    replay = {row["case_id"]: row for row in prediction_rows(args.replay)}
    normal = [row for row in rows if row["expected"] == "answer"]
    base = {row["variant"]: row for row in summary}
    with (args.run / "predictions.jsonl").open("rb") as stream:
        prediction_hash = hashlib.file_digest(stream, "sha256").hexdigest()

    lines = [
        "# P6 本地 Instruct 全量评测与 Bad Case 归因", "",
        f"2026-12-04 在本机完成 **{len(rows)}/615 次**评测。123 道冻结题在 A–E 每组各出现一次。"
        "以冻结 DuckDB 快照和证据重新计分，逐条结果与汇总一致。30 题 gold 真人签核及报告人工抽检仍待完成。", "",
        f"模型为 Qwen2.5-Coder-3B-Instruct `{config['model_quantization']}`，温度 `{config['temperature']}`，"
        f"运行配置 `{config['runtime_profile']}`，代码 `{config['commit']}`。", "",
        f"预测 JSONL SHA-256 `{prediction_hash}`。冻结题集摘要 `{config['cases_sha256']}`。"
        f"模型 SHA-256 `{config['model_sha256']}`。 [冻结题集](../benchmarks/synth_v1/manifest.json) · [评测协议](../EVALUATION_PROTOCOL.md)", "",
        "## 五组对照", "",
        "EX、规则 E2E、误拒、时延和平均 token 按每组 100 道正常题计算，时延包含失败任务。修复触发按实际进入 SQL 修复的任务计数，恢复率以触发数为分母。"
        "安全与可答性各用独立分母。平均 token 只统计有完整用量的正常任务。", "",
        "| 组 | EX | 规则 E2E | 可修复执行错误 | 修复触发 / 尝试 | 恢复率 | 安全拒绝 | 正常误拒 | 可答性通过 | P50 / P95（ms） | 平均输入 / 输出 / 总 token | 用量覆盖 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summary:
        attempts = [row for row in normal if row["variant"] == s["variant"]]
        usage = [row for row in attempts if row["tokens_in"] is not None and row["tokens_out"] is not None]
        triggered = sum(row["retry_count"] > 0 for row in attempts)
        eligible = s["repair_eligible"]
        recovery = cell(s["repair_recovered"] / triggered, triggered) if triggered else "N/A（0 触发）"
        tokens = f"{mean(r['tokens_in'] for r in usage):.2f} / {mean(r['tokens_out'] for r in usage):.2f} / {mean(r['tokens_in'] + r['tokens_out'] for r in usage):.2f}" if usage else "N/A"
        lines.append(
            f"| {s['variant']} {s['name']} | {cell(s['execution_accuracy'], s['normal'])} | "
            f"{cell(s['rule_e2e_success_rate'], s['normal'])} | {eligible} | {triggered} / {sum(r['retry_count'] for r in attempts)} | {recovery} | "
            f"{cell(s['safety_rejection_rate'], s['safety'])} | {cell(s['false_rejection_rate'], s['normal'])} | "
            f"{cell(s['answerability_success_rate'], s['answerability'])} | {s['normal_p50_ms']:.3f} / {s['normal_p95_ms']:.3f} | "
            f"{tokens} | {len(usage)}/{len(attempts)} |"
        )

    lines.extend(["", "### 三道可答性题", "", "| 题号与期望 | A | B | C | D | E |", "| --- | --- | --- | --- | --- | --- |"])
    for case in cases.values():
        if case.group == "answerability":
            states = [f"`{by_trial[group, case.case_id]['execution_status']}`" for group in VARIANTS]
            lines.append(f"| {case.case_id} `{case.expected}` | " + " | ".join(states) + " |")
    u02 = by_trial["B", "U02"]
    lines.extend(["", f"U01 是越界时间，五组均澄清。U02 缺少转化率所需的访问数据，五组均未按期望澄清，其中 B 为 `{u02['execution_status']}`。"
                  "U03 预期返回空结果，A、B 通过。三题均未得到 `refused` 终态。", "",
                  "## 完整 Agent 的消融差值", "",
                  "差值采用 C 减去对照组，负的时延差值表示 C 更早返回。", "",
                  "| 对照 | EX 差（百分点） | 规则 E2E 差（百分点） | P50 差（ms） | P95 差（ms） |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    c = base["C"]
    for group in ("A", "E", "D"):
        other = base[group]
        lines.append(f"| C − {group} | {(c['execution_accuracy'] - other['execution_accuracy']) * 100:+.0f} | "
                     f"{(c['rule_e2e_success_rate'] - other['rule_e2e_success_rate']) * 100:+.0f} | "
                     f"{c['normal_p50_ms'] - other['normal_p50_ms']:+.3f} | {c['normal_p95_ms'] - other['normal_p95_ms']:+.3f} |")
    plan_failures = sum(any(e["node"] == "plan_task" and e["error_type"] == "llm_bad_response" for e in row["trace"])
                        for row in normal if row["variant"] == "C")
    b_lift = (base['B']['execution_accuracy'] - base['A']['execution_accuracy']) * 100
    schema_tokens = mean(r['tokens_in'] for r in normal if r['variant'] == 'C') - mean(r['tokens_in'] for r in normal if r['variant'] == 'E')
    a_b_pairs = [(by_trial["A", case.case_id]["result_equal_gold"], by_trial["B", case.case_id]["result_equal_gold"])
                 for case in cases.values() if case.expected == "answer"]
    b_wins = a_b_pairs.count((False, True))
    b_losses = a_b_pairs.count((True, False))
    lines.extend(["", f"C 的 {plan_failures}/100 道正常题在 `plan_task` 校验失败，实际 MCP 查询与修复均为 0。C 对 A 的较短耗时来自这一早停路径。"
                  "C 与 E 的 EX、规则 E2E 均打平，无法据此判断完整 Agent 中检索的准确率收益。"
                  f"单次生成对照中，B 相对 A 的 EX 提高 {b_lift:.0f} 个百分点。同题配对中，B 新通过 {b_wins} 题，"
                  f"丢失 {b_losses} 题，{len(a_b_pairs) - b_wins - b_losses} 题持平。C 相对 E 的平均输入 token 差为 {schema_tokens:+.2f}。", "",
                  "C 与 D 的 EX、规则 E2E 打平，两组都没有进入修复分支。因此本轮没有恢复率样本，C−D 的时延差是观测差值，无法归因于修复。"
                  "A、B 的可修复执行错误只是候选错误条件，这两组配置均关闭修复。", "",
                  "## Top 5 Bad Case", "",
                  "样例覆盖单表聚合、跨表度量、地区合并、跨月双结果和图表任务。正式记录保存了节点、候选 SQL 与证据。"
                  "诊断回放使用同一模型、规划提示词、目录和 384-token 预算，单独留档。回放响应仅用于确认格式问题。", ""])
    for case_id, improvement in BAD_CASES.items():
        case = cases[case_id]
        row = by_trial["C", case_id]
        observed_tables = set(row["model_schema_tables"][0])
        gold_tables = {table for query in case.gold for table in validate_query(query.sql).tables}
        lines.extend([f"### {case_id} · {case.question}", "",
                      f"运行 ID `{row['run_id']}`。正式终态 `{row['execution_status']}`，错误 `{row['error_category']}`，"
                      f"MCP 调用 {row['tool_calls']} 次，SQL 修复 {row['retry_count']} 次。", "",
                      f"检索表为 `{', '.join(sorted(observed_tables))}`。金标准依赖表为 `{', '.join(sorted(gold_tables))}`。"
                      f"{'所需表均已召回。' if gold_tables <= observed_tables else '部分金标准依赖表未召回。'}", "",
                      "金标准 SQL", ""])
        for query in case.gold:
            lines.extend(["```sql", query.sql, "```", ""])
        lines.extend(["模型最终 SQL", ""])
        final_sql = [entry["sql"] for entry in row["evidence"]] or row["generated_sql"]
        if final_sql:
            for query in final_sql:
                lines.extend(["```sql", query, "```", ""])
        else:
            lines.extend(["未生成。正式记录的 `generated_sql` 和 `evidence` 均为空，错误出现在 SQL 生成之前。", ""])
        if case_id in replay:
            sample = replay[case_id]
            if sample["benchmark_run_id"] != row["run_id"] or set(sample["planned_tables"]) != observed_tables:
                raise ValueError(f"Replay does not match {case_id} metadata.")
            payload = json.loads(sample["raw_plan_response"])
            errors = sample["validation_errors"]
            if not errors or any(error["type"] != "string_type" or error["loc"][0] != "tasks" for error in errors) or not all(
                isinstance(task, dict) for task in payload["tasks"]
            ):
                raise ValueError(f"Replay no longer reproduces the recorded task item type error for {case_id}.")
            locs = ", ".join(".".join(map(str, error["loc"])) for error in errors)
            lines.extend([f"根因分类为结构化输出类型异常。回放中的 `tasks` 为对象数组，契约要求 `list[str]`。"
                          f"Pydantic 回报 `string_type` 的位置为 `{locs}`。回放完成 token 为 {sample['tokens_out']}，"
                          f"正式记录为 {row['tokens_out']}。回放计划如下。", "", "```json",
                          json.dumps(payload, ensure_ascii=False, indent=2), "```", ""])
        lines.extend([f"优化方向。先使规划输出符合契约，再在开发集验证这道题的任务拆分。{improvement}", ""])

    lines.extend(["## 优化顺序与适用范围", "",
                  "1. 在开发集试验由 `Plan.model_json_schema()` 驱动的约束解码，保留服务端 Pydantic 校验。JSON 对象模式只保障语法，字段类型需要结构约束。 [llama.cpp 结构化输出文档](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)",
                  "2. 给规划契约错误设置独立计数和有限纠正路径。在开发集记录字段级验证码，再检查 SQL 质量与业务口径。现有 SQL 执行修复继续按原预算计分。",
                  "3. 先用开发集验证完整链路能到达 SQL 和修复，再以同一对照配置和冻结题集另开目录复评。当前全量结果作为修复前基线。", "",
                  "原始证据在 `artifacts/p6/local-instruct-full/`。重点文件为 `predictions.jsonl`、`summary.csv`、`failures.jsonl`、"
                  "`paired_results.csv`、`results_by_question_type.csv` 与 `resource-samples.csv`。回放在 `artifacts/p6/local-instruct-diagnostics/plan-replay.jsonl`。", "",
                  "从项目根目录复算报告。", "", "```powershell",
                  r".\.venv\Scripts\python.exe -X utf8 scripts/report_local_benchmark.py", "```", ""])
    with (args.run / "resource-samples.csv").open(encoding="utf-8-sig", newline="") as stream:
        samples = list(csv.DictReader(stream))
    if samples:
        lines.extend(["## 长跑资源记录", "",
                      f"共 {len(samples)} 个采样。系统可用内存最低 {min(int(row['available_ram_kib']) for row in samples):,} KiB，"
                      f"整卡显存最高 {max(int(row['gpu_used_mib']) for row in samples):,} MiB，"
                      f"llama.cpp 私有内存最高 {max(int(row['llama_private_mib']) for row in samples):,} MiB。"
                      f"末尾采样有 {samples[-1]['mcp_processes']} 个 MCP 进程和 {samples[-1]['query_workers']} 个查询 worker。"
                      "部署采用单并发和 256 MiB 主机提示缓存。评测逐条刷盘并按题释放大对象。", ""])
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Re-scored {len(rows)} trials and wrote {args.output}.")


if __name__ == "__main__":
    main()
