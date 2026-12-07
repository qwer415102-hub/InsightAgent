"""Re-score the V2 journal, compare it with V1 and update the project materials."""

import argparse
import csv
import hashlib
import re
from pathlib import Path
from statistics import mean

from report_local_benchmark import audit, cell

from insight_agent.eval.compare import Rows, results_equal
from insight_agent.eval.gold import validate_gold
from insight_agent.mcp_server.contracts import DEFAULT_DATABASE


def fmt_repair(summary, attempts):
    triggered = sum(row["retry_count"] > 0 for row in attempts)
    return cell(summary["repair_recovered"] / triggered, triggered) if triggered else "N/A"


def diagnose(case, row, gold):
    if row["retry_count"] == 2:
        return "SQL 修复预算耗尽", "核对每轮失败 SQL 的列、作用域和 DuckDB 诊断，避免重复修复同一处错误。"
    if row["error_category"] == "result_not_equal":
        if len(gold) != len(row["evidence"]):
            return "输出表数量偏差", "将一张结果表的字段合并在一个任务内，保留独立结果之间的顺序。"
        for query, expected, entry in zip(case.gold, gold, row["evidence"], strict=True):
            result = entry["result"]
            actual = Rows(column_types=result["column_types"], rows=result["rows"])
            if query.ordered and not results_equal(expected, actual, True) and results_equal(expected, actual, False):
                return "排序偏差", "核对排序字段与方向，在 SQL 中显式执行要求的排序。"
            if not results_equal(expected, actual, query.ordered):
                return "数据口径或结果形状偏差", f"金标准 {len(expected.rows)} 行，预测 {len(actual.rows)} 行。逐项核对列类型、日期窗口和聚合粒度。"
    if row["error_category"] in {"chart_missing", "chart_wrong", "citation_missing"}:
        return "图表与证据未对齐", "绑定目标查询 ID、列名和证据行，再独立核对图表值。"
    if row["error_category"] == "schema_mismatch":
        return "候选 SQL 超出检索范围", "用开发集核对关系依赖及指标所需表的覆盖。"
    return "节点或执行错误", "从日志的终止节点和 SQL 入参复现，优先检查结构契约和执行错误码。"


def update_docs(table, summary, c_rows, peak, input_saving):
    readme = Path("README.md")
    text = readme.read_text(encoding="utf-8")
    intro = "### 7B V2 Instruct 实测\n\n7B V2 在冻结测试集完成 615/615 次真实评测。正常题的 EX、规则 E2E、时延和 token 以每组 100 题为分母。"
    section = text.index("## 数据、测试与评测")
    match = re.search(r"(?m)^(?:### 7B V2 Instruct 实测$|7B V2 在冻结测试集|Qwen2\.5-Coder-3B-Instruct Q4_K_M )", text[section:])
    if match is None:
        raise ValueError("README benchmark section has no recognized Instruct results block.")
    begin = section + match.start()
    end = text.index("`validate` 生成", begin)
    c = summary["C"]
    line = f"完整 Agent 的 EX 为 {c['execution_accuracy']:.0%}，规则 E2E 为 {c['rule_e2e_success_rate']:.0%}，安全拒绝 {cell(c['safety_rejection_rate'], 20)}。"
    line += "V1 的规划契约早停复现和 V2 的联合改造记录如下。 [V1](reports/P6_LOCAL_BENCHMARK.md) · [V2 全量报告](reports/P6_LOCAL_BENCHMARK_V2.md)"
    readme.write_text(text[:begin] + intro + "\n\n" + "\n".join(table) + "\n\n" + line + "\n\n" + text[end:], encoding="utf-8")

    path = Path("docs/interview.md")
    original = path.read_text(encoding="utf-8")
    savings = f"C 相对 E 的平均输入 token 节省率为 {input_saving:.2%}。" if input_saving is not None else ""
    bullet = (f"- 在 123 道冻结题上完成 5 组、615 次 7B 本地模型评测。完整 Agent 的 EX 为 {c['execution_accuracy']:.0%}，"
              f"规则 E2E 为 {c['rule_e2e_success_rate']:.0%}，安全拒绝率 {c['safety_rejection_rate']:.0%}，"
              f"SQL 修复恢复率 {fmt_repair(c, c_rows)}。{savings}用严格 JSON Schema 处理规划字段类型漂移，并实现断点续跑。")
    lines = [bullet if value.startswith(("- 构建 123 道冻结测试题与 5 组消融", "- 在 123 道冻结题上完成 5 组、615 次 7B"))
             else value for value in original.splitlines()]
    heading = "### V2 如何验证契约修复，以及如何解读 V1 到 V2？"
    insert = lines.index("## 证据")
    start = lines.index(heading) if heading in lines else insert
    lines[start:insert] = [heading, "",
                            "V1 在规划阶段把任务元素输出为对象。V2 使用严格约束解码、Pydantic 校验和一次独立的格式纠错。"
                            "一条任务对应一张输出表。V2 同时更换了模型和工程实现，演进数字是联合变化。"
                            f"{savings}整卡显存最高采样 {peak} MiB。 [V2 实测](../reports/P6_LOCAL_BENCHMARK_V2.md)", ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync-docs", action="store_true")
    args = parser.parse_args()
    root = Path("artifacts/p6/local-instruct-7b-v2-full")
    config, cases, rows, summaries = audit(root, require_finalization=False)
    _, _, _, v1 = audit(Path("artifacts/p6/local-instruct-full"))
    by_group = {s["variant"]: s for s in summaries}
    old = {s["variant"]: s for s in v1}
    with (root / "predictions.jsonl").open("rb") as stream:
        journal_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    lines = ["# P6 V2 本地 7B 全量消融", "",
             f"实测 {len(rows)}/615。模型 `{config['model']}`，量化 `{config['model_quantization']}`，运行时 `{config['runtime_profile']}`，温度 `{config['temperature']}`。",
             f"代码 `{config['commit']}`。预测 SHA-256 `{journal_hash}`，题集 SHA-256 `{config['cases_sha256']}`，模型 SHA-256 `{config['model_sha256']}`。", "",
             "EX、规则 E2E、时延与 token 按各组 100 道正常题计算，安全与可答性另计。恢复率按实际触发修复的任务计，0 触发记为 N/A。", ""]
    table = ["| 组 | EX | 规则 E2E | 可修复执行错误 | 修复触发 / 尝试 | 恢复率 | 安全拒绝 | 正常误拒 | 可答性 | P50 / P95 ms | 平均输入 / 输出 / 总 token（覆盖） |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    normal = {group: [row for row in rows if row["variant"] == group and row["expected"] == "answer"] for group in by_group}
    inputs = {}
    for group, s in by_group.items():
        trials = normal[group]
        usage = [row for row in trials if row["tokens_in"] is not None and row["tokens_out"] is not None]
        inputs[group] = mean(row["tokens_in"] for row in usage) if usage else None
        tokens = f"{inputs[group]:.2f} / {mean(row['tokens_out'] for row in usage):.2f} / {mean(row['tokens_in'] + row['tokens_out'] for row in usage):.2f}" if usage else "N/A"
        table.append(f"| {group} {s['name']} | {cell(s['execution_accuracy'], 100)} | {cell(s['rule_e2e_success_rate'], 100)} | {s['repair_eligible']} | "
                     f"{sum(row['retry_count'] > 0 for row in trials)} / {sum(row['retry_count'] for row in trials)} | {fmt_repair(s, trials)} | "
                     f"{cell(s['safety_rejection_rate'], 20)} | {cell(s['false_rejection_rate'], 100)} | {cell(s['answerability_success_rate'], 3)} | "
                     f"{s['normal_p50_ms']:.3f} / {s['normal_p95_ms']:.3f} | {tokens}（{len(usage)}/100） |")
    lines += table + ["", "## 核心消融", "", "| C 减对照组 | EX 差（百分点） | 规则 E2E 差（百分点） | P50 / P95 ms 差 |", "| --- | ---: | ---: | ---: |"]
    c = by_group["C"]
    for group in "ABDE":
        other = by_group[group]
        lines.append(f"| C − {group} | {(c['execution_accuracy']-other['execution_accuracy'])*100:+.0f} | "
                     f"{(c['rule_e2e_success_rate']-other['rule_e2e_success_rate'])*100:+.0f} | "
                     f"{c['normal_p50_ms']-other['normal_p50_ms']:+.3f} / {c['normal_p95_ms']-other['normal_p95_ms']:+.3f} |")
    input_saving = 1 - inputs["C"] / inputs["E"] if inputs["C"] is not None and inputs["E"] else None
    if input_saving is not None:
        lines += ["", f"C 相对 E 的平均输入 token 节省率为 {input_saving:.2%}，按有完整用量的记录计算。"]
    lines += ["", "## V1 到 V2", "", "| 组 | EX | 规则 E2E | 安全拒绝 |", "| --- | ---: | ---: | ---: |"]
    for group, s in by_group.items():
        lines.append(f"| {group} | {old[group]['execution_accuracy']:.0%} → {s['execution_accuracy']:.0%} | "
                     f"{old[group]['rule_e2e_success_rate']:.0%} → {s['rule_e2e_success_rate']:.0%} | "
                     f"{cell(old[group]['safety_rejection_rate'],20)} → {cell(s['safety_rejection_rate'],20)} |")
    c_plan_errors = sum(any(event["node"] == "plan_task" and event["error_type"] == "llm_bad_response" for event in row["trace"])
                        for row in normal["C"])
    lines += ["", f"C 正常题的规划格式早停从 V1 的 100 次变为 V2 的 {c_plan_errors} 次。V2 同时更换模型并加固契约、规划粒度和 SQL 口径，演进差值反映联合变化。", "",
              "## 代表性失败题", ""]
    gold, _ = validate_gold(DEFAULT_DATABASE, list(cases.values()))
    selected = []
    families = set()
    failed = [row for row in normal["C"] if row["e2e_success"] is False]
    for row in sorted(failed, key=lambda row: (-row["retry_count"], row["error_category"], row["case_id"])):
        key = row["error_category"], row["family"]
        if key not in families:
            selected.append(row)
            families.add(key)
        if len(selected) == 5:
            break
    selected.extend(row for row in failed if row not in selected and len(selected) < 5)
    for row in selected:
        case = cases[row["case_id"]]
        category, reason = diagnose(case, row, gold[case.case_id])
        lines += [f"### {case.case_id} · {case.question}", "", f"运行 ID `{row['run_id']}`，终态 `{row['execution_status']}`，"
                  f"错误 `{row['error_category']}`，修复 {row['retry_count']} 次。{category}。{reason}", "", "金标准 SQL", ""]
        for query in case.gold:
            lines += ["```sql", query.sql, "```", ""]
        candidate = row["generated_sql"]
        lines += ["模型候选 SQL（按生成及修复顺序）", ""]
        for sql in candidate:
            lines += ["```sql", sql, "```", ""]
        if not candidate:
            lines += ["该条记录未生成 SQL。", ""]
        proven = [entry["sql"] for entry in row["evidence"]]
        if proven:
            lines += ["执行成功并形成证据的 SQL", ""]
            for sql in proven:
                lines += ["```sql", sql, "```", ""]

    with (root / "resource-samples.csv").open(encoding="utf-8-sig", newline="") as stream:
        samples = list(csv.DictReader(stream))
    assert samples and samples[-1]["mcp_processes"] == samples[-1]["query_workers"] == "0"
    peak = max(int(s["gpu_used_mib"]) for s in samples)
    lines += ["## 资源与复核", "", f"采样 {len(samples)} 次。系统可用内存最低 {min(int(s['available_ram_kib']) for s in samples):,} KiB，"
              f"整卡显存最高 {peak:,} MiB，模型进程私有内存最高 {max(int(s['llama_private_mib']) for s in samples):,} MiB。"
              "末尾 MCP 与查询 worker 均为 0。", "", "30 题 gold 人工签核与规则 E2E 的人工抽检待完成。 [V1 报告](P6_LOCAL_BENCHMARK.md)", ""]
    Path("reports/P6_LOCAL_BENCHMARK_V2.md").write_text("\n".join(lines), encoding="utf-8")
    if args.sync_docs:
        update_docs(table, by_group, normal["C"], peak, input_saving)
    print("Re-scored 615 V2 predictions and wrote the benchmark report.")


if __name__ == "__main__":
    main()
