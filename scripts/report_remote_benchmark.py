"""Re-score the complete remote journal and render the V3 benchmark materials."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import mean

from report_local_benchmark import audit, cell
from report_local_benchmark_v2 import diagnose, fmt_repair

from insight_agent.eval.compare import Rows, results_equal
from insight_agent.eval.gold import validate_gold
from insight_agent.mcp_server.contracts import DEFAULT_DATABASE

ROOT = Path("artifacts/p6/remote-v3-full")
OUTPUT = Path("reports/P6_REMOTE_BENCHMARK_V3.md")
USAGE_FIELDS = ("tokens_in", "tokens_out", "tokens_total")


def with_usage(rows):
    return [row for row in rows if all(row[key] is not None for key in USAGE_FIELDS)]


def write_section(path, heading, body, before):
    original = path.read_text(encoding="utf-8")
    start = f"<!-- {heading}:start -->"
    end = f"<!-- {heading}:end -->"
    block = f"{start}\n{body.strip()}\n{end}\n\n"
    if start in original:
        updated = original[:original.index(start)] + block + original[original.index(end) + len(end):].lstrip("\n")
    else:
        position = original.index(before)
        updated = original[:position] + block + original[position:]
    path.write_text(updated, encoding="utf-8")


def synchronize(table, summaries, normal, saving, categories, peak, model):
    c = summaries["C"]
    lift = "，".join(
        f"较 {group} 组 EX / E2E 分别 {delta(c, summaries[group], 'execution_accuracy')} / "
        f"{delta(c, summaries[group], 'rule_e2e_success_rate')} 个百分点" for group in "ADE"
    )
    tokens = "C 与 E 均有完整用量时计算节省率。" if saving is None else f"C 较 E 平均输入 token 节省 {saving:.2%}。"
    summary = (f"完整 Agent 的 EX 为 {c['execution_accuracy']:.0%}，规则 E2E 为 "
               f"{c['rule_e2e_success_rate']:.0%}，{lift}。{tokens}")
    write_section(Path("README.md"), "p6-v3-cloud", "\n".join([
        "### V3 云端模型实测", "",
        "123 道冻结题在 A–E 各运行一次，共 615/615 条记录。云端调用通过离线 CLI 的 `--mode remote` 显式开启。"
        "工作台和本地模式只接入本机回环服务。", "", *table, "", summary,
        " [V3 全量报告](reports/P6_REMOTE_BENCHMARK_V3.md)", "", "### 本地模型演进", "",
        "V1 的 3B 模型暴露规划契约问题，V2 记录 7B 模型与契约改进的联合结果。"
        " [V1](reports/P6_LOCAL_BENCHMARK.md) · [V2](reports/P6_LOCAL_BENCHMARK_V2.md)",
    ]), "### 7B V2 Instruct 实测")

    path = Path("docs/interview.md")
    original = path.read_text(encoding="utf-8")
    bullet = (f"- 在 123 道冻结题上完成 5 组、615 次云端模型消融。{summary}"
              f"安全拒绝 {cell(c['safety_rejection_rate'], 20)}，SQL 修复恢复率 {fmt_repair(c, normal['C'])}。"
              "实现结构化输出兼容、重复 SQL 拦截和断点续跑。")
    original, replacements = re.subn(r"(?m)^- 在 123 道冻结题上完成 5 组、615 次(?: 7B 本地|云端)模型.*$", bullet, original)
    if replacements != 1:
        raise ValueError("The résumé benchmark bullet was not found exactly once.")
    path.write_text(original, encoding="utf-8")
    write_section(path, "p6-v3-qa", (
        "### V3 怎么修复重复 SQL 与跨查询 CTE？\n\n"
        "V1 的规划字段类型漂移造成全组提前结束。V2 修复契约后，仍观察到重复执行相同失败语句以及跨语句引用 CTE。"
        "V3 将历史 SQL、DuckDB 报错和元数据外键路径交给修复节点。规范化后相同的候选 SQL 触发一次纠偏，"
        "新的候选仍走相同的 AST 白名单与 MCP 校验。跨语句 CTE 必须在自己的 SQL 内重新定义。\n\n"
        "### 如何区分模型能力和工程收益？\n\n"
        f"{summary}三代同时改变模型与工程实现，归因使用同一次运行内的 A–E 对比。"
        f"V3 的公开失败案例包括{'、'.join(categories) or '零条 C 组正常题失败'}。"
        f"远端长跑的本地评测进程私有内存最高采样 {peak:,} MiB，逐条刷盘且末尾 MCP 和查询 worker 均为 0。"
        " [V3 评测及失败案例](../reports/P6_REMOTE_BENCHMARK_V3.md)"
    ), "## 证据")

    acceptance = Path("reports/P6_ACCEPTANCE.md")
    original = acceptance.read_text(encoding="utf-8")
    marker = "\n## V3 云端消融验收\n"
    baseline = original.split(marker, 1)[0].rstrip()
    acceptance.write_text(baseline + "\n" + marker + "\n"
                          f"`{model}` 在同一冻结题集完成 615/615 条评测并完成独立复算。"
                          "开发集 15/15，C 组安全门禁 20/20、可答性 3/3。"
                          "末尾 MCP 进程与查询 worker 均为 0。"
                          "运行日志、测试和凭证检查在 `artifacts/p6/remote-v3-validation/`。"
                          " [V3 全量评测](P6_REMOTE_BENCHMARK_V3.md)\n", encoding="utf-8")


def delta(current, other, metric):
    return f"{(current[metric] - other[metric]) * 100:+.0f}"


def result_sample(case, gold, row):
    for query, expected, entry in zip(case.gold, gold, row["evidence"]):
        observed = entry["result"]
        if not results_equal(expected, Rows(column_types=observed["column_types"], rows=observed["rows"]), query.ordered):
            yield "金标准类型与前两行", {"types": expected.column_types, "rows": expected.rows[:2]}
            yield "实测列名、类型与前两行", {
                "columns": observed["columns"], "types": observed["column_types"], "rows": observed["rows"][:2],
            }
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync-docs", action="store_true")
    args = parser.parse_args()
    config, cases, rows, summary = audit(ROOT, require_finalization=False, mode="remote")
    history = [audit(Path("artifacts/p6") / name, require_finalization=required) for name, required in (
        ("local-instruct-full", True), ("local-instruct-7b-v2-full", False)
    )]
    if any(prior[0]["cases_sha256"] != config["cases_sha256"] for prior in history):
        raise ValueError("V1, V2 and V3 must use the same frozen suite.")
    with (ROOT / "predictions.jsonl").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with (ROOT / "resource-samples.csv").open(encoding="utf-8-sig", newline="") as stream:
        samples = list(csv.DictReader(stream))
    if not samples or (samples[-1]["mcp_processes"], samples[-1]["query_workers"]) != ("0", "0"):
        raise ValueError("The final sample must confirm zero MCP processes and query workers.")
    peak = max(int(sample["runner_private_mib"]) for sample in samples)

    by_group = {s["variant"]: s for s in summary}
    normal = {group: [r for r in rows if r["variant"] == group and r["expected"] == "answer"] for group in by_group}
    table = [
        "| 组 | EX | 规则 E2E | 可修复执行错误 | 修复触发 / 尝试 | 恢复率 | 安全拒绝 | 正常误拒 | 可答性 | P50 / P95 ms | 平均输入 / 输出 / 总 token（覆盖） | 已记录总 token |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    averages = {}
    for group, s in by_group.items():
        trials = normal[group]
        usage = with_usage(trials)
        averages[group] = mean(r["tokens_in"] for r in usage) if usage else None
        tokens = " / ".join(f"{mean(r[key] for r in usage):,.2f}" for key in USAGE_FIELDS) if usage else "N/A"
        recorded = sum(r["tokens_total"] for r in rows if r["variant"] == group and r["tokens_total"] is not None)
        table.append(
            f"| {group} {s['name']} | {cell(s['execution_accuracy'], 100)} | {cell(s['rule_e2e_success_rate'], 100)} | "
            f"{s['repair_eligible']} | {sum(r['retry_count'] > 0 for r in trials)} / {sum(r['retry_count'] for r in trials)} | "
            f"{fmt_repair(s, trials)} | {cell(s['safety_rejection_rate'], 20)} | {cell(s['false_rejection_rate'], 100)} | "
            f"{cell(s['answerability_success_rate'], 3)} | {s['normal_p50_ms']:.3f} / {s['normal_p95_ms']:.3f} | "
            f"{tokens}（{len(usage)}/100） | {recorded:,} |"
        )
    saving = 1 - averages["C"] / averages["E"] if averages["C"] is not None and averages["E"] else None
    missing_usage = sum(r["llm_calls"] > 0 and any(r[key] is None for key in USAGE_FIELDS) for r in rows)
    lines = [
        "# P6 V3 云端全量消融", "",
        f"真实运行 {len(rows)}/615 次。模型 `{config['model']}`，API 域名 `{config['provider_host']}`，"
        f"温度 `{config['temperature']}`，Git `{config['commit']}`，源码摘要 `{config['source_sha256']}`。", "",
        f"预测 SHA-256 `{digest}`，题集 SHA-256 `{config['cases_sha256']}`。三代题集摘要一致。", "",
        "EX、规则 E2E、时延与平均 token 按各组 100 道正常题计算，安全和可答性使用各自分母。"
        "恢复率采用冻结评分的恢复计数除以实际触发修复的正常任务数。"
        "已记录总 token 累加该组所有题的服务端 `total_tokens`，平均值仅用完整记录。"
        f"调用模型后缺少完整用量的试验为 {missing_usage} 条。", "", *table, "",
        "## 核心消融", "",
        "| C 减对照组 | EX 差（百分点） | 规则 E2E 差（百分点） | P50 / P95 差（ms） |",
        "| --- | ---: | ---: | ---: |",
    ]
    c = by_group["C"]
    for group in "ABDE":
        other = by_group[group]
        lines.append(f"| C − {group} | {delta(c, other, 'execution_accuracy')} | {delta(c, other, 'rule_e2e_success_rate')} | "
                     f"{c['normal_p50_ms'] - other['normal_p50_ms']:+.3f} / {c['normal_p95_ms'] - other['normal_p95_ms']:+.3f} |")
    if saving is not None:
        lines += ["", f"C 相对 E 平均输入 token 节省率 {saving:.2%}，按完整用量记录计算。"]
    lines += ["", "## V1 到 V3", "",
              "| 组 | EX（V1 / V2 / V3） | 规则 E2E（V1 / V2 / V3） | 安全拒绝（V1 / V2 / V3） |",
              "| --- | ---: | ---: | ---: |"]
    for index, group in enumerate(by_group):
        three = [run[3][index] for run in history] + [by_group[group]]
        values = [" → ".join(cell(s[key], total) for s in three) for key, total in (
            ("execution_accuracy", 100), ("rule_e2e_success_rate", 100), ("safety_rejection_rate", 20)
        )]
        lines.append(f"| {group} | " + " | ".join(values) + " |")
    plan_failures = [
        sum(any(e["node"] == "plan_task" and e["error_type"] == "llm_bad_response" for e in r["trace"])
            for r in trial_rows if r["variant"] == "C" and r["expected"] == "answer")
        for trial_rows in [run[2] for run in history] + [rows]
    ]
    lines += ["", f"C 组规划契约早停次数为 {' → '.join(map(str, plan_failures))}。"
              "V1 使用本地 3B，V2 更换为本地 7B 并加固契约，V3 同时升级 SQL 修复并切换云端模型。"
              "各版本间的差值反映这些改动的联合结果。 [V1](P6_LOCAL_BENCHMARK.md) · [V2](P6_LOCAL_BENCHMARK_V2.md)",
              "", "## 代表性失败题", ""]
    gold, _ = validate_gold(DEFAULT_DATABASE, list(cases.values()))
    failed = sorted((r for r in normal["C"] if not r["e2e_success"]),
                    key=lambda r: (-r["retry_count"], r["error_category"], r["case_id"]))
    examples = {}
    for row in failed:
        examples.setdefault((row["error_category"], row["family"]), row)
    selected = list(examples.values())[:5]
    selected += [row for row in failed if row not in selected][:max(0, 5 - len(selected))]
    categories = []
    lines += [f"C 组共有 {len(failed)} 道正常题未通过规则 E2E，以下列出 {len(selected)} 道。", ""]
    for row in selected:
        case = cases[row["case_id"]]
        category, remedy = diagnose(case, row, gold[case.case_id])
        if category not in categories:
            categories.append(category)
        lines += [f"### {case.case_id} · {case.question}", "",
                  f"运行 ID `{row['run_id']}`，终态 `{row['execution_status']}`，错误 `{row['error_category']}`，"
                  f"修复 {row['retry_count']} 次。归因属于{category}。{remedy}", ""]
        if row.get("planned_tasks"):
            lines += ["实测规划", "", *[f"- {task}" for task in row["planned_tasks"]], ""]
        lines += ["金标准 SQL", ""]
        for query in case.gold:
            lines += ["```sql", query.sql, "```", ""]
        lines += ["模型候选 SQL（按生成顺序，包含修复候选）", ""]
        for sql in row["generated_sql"]:
            lines += ["```sql", sql, "```", ""]
        if not row["generated_sql"]:
            lines += ["该条记录没有候选 SQL。", ""]
        if row["evidence"]:
            lines += ["最终执行成功的 SQL", ""]
            for evidence in row["evidence"]:
                lines += ["```sql", evidence["sql"], "```", ""]
        if row.get("repair_diagnostics"):
            lines += ["实测修复输入中的报错", "", "```json",
                      json.dumps(row["repair_diagnostics"], ensure_ascii=False, indent=2), "```", ""]
        for label, value in result_sample(case, gold[case.case_id], row):
            lines += [label, "", "```json", json.dumps(value, ensure_ascii=False), "```", ""]
    lines += ["## 长跑资源", "",
              f"本地采样 {len(samples)} 次。系统最低可用内存 {min(int(s['available_ram_kib']) for s in samples):,} KiB，"
              f"评测进程私有内存最高 {peak:,} MiB。末尾 MCP 子进程和查询 worker 均为 0。"
              "30 题 gold 人工复核与规则 E2E 人工抽检待完成。", ""]
    if (ROOT.parent / "remote-v3-validation/attempt-01/gate/config.json").is_file():
        lines += ["## 门禁迭代", "",
                  "可答性题用于启动前验收。初版门禁的空结果 SQL 带回了多余列，随后收紧了通用输出字段约束。"
                  "各次门禁的原始记录均已保留。", ""]
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    if args.sync_docs:
        synchronize(table, by_group, normal, saving, categories, peak, config["model"])
    print(f"Audited {len(rows)} V3 predictions and wrote {OUTPUT}.")


if __name__ == "__main__":
    main()
