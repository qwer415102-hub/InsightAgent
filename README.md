# InsightAgent

面向中文业务问答的 NL2SQL Agent。输入一个业务问题，工作台返回查询结果、统计或图表，并通过 query_id 查看执行 SQL 与证据行。

![InsightAgent 分析工作台](docs/images/workbench-result.png)

## 实现

- LangGraph StateGraph 编排可答性判断、动态 Schema 检索、SQL 规划与执行、错误分类和限次修复。
- MCP SDK 客户端通过 stdio 调用 DuckDB 查询服务。服务端使用 SQLGlot AST 白名单与只读连接，报告按 query_id 关联 SQL、结果行与图表。
- FastAPI 提供任务接口，Streamlit 展示分析结果、查询证据与[执行轨迹](docs/images/workbench-trace.png)。

## 运行演示

在 PowerShell 中使用 Python 3.12。从仓库根目录启动服务。

~~~powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install --only-binary=:all: -r requirements-lock.txt
& $py -m pip install --no-build-isolation --no-deps -e .
& $py -X utf8 scripts/seed_database.py
& $py -X utf8 -m uvicorn insight_agent.api.main:create_app --factory --host 127.0.0.1 --port 8010 --no-proxy-headers
~~~

在另一终端运行以下命令。打开本地工作台，选择「离线演示」中的「修复后返回趋势」，查看图表、证据和执行轨迹。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -m streamlit run ui/app.py
~~~

## 实测

在合成电商数据集 synth-v1 上使用 qwen-plus（温度 0）完成五组共 615 次云端评测。每组包含 100 道常规、20 道安全及 3 道可答性用例。执行准确率按 SQL 结果与金标比较，规则端到端通过率另外核验完成状态及适用的图表条件。

| 方案 | 常规 SQL 执行准确率 | 规则端到端通过率 | 安全用例拒绝 |
| --- | ---: | ---: | ---: |
| Direct-SQL | 69/100 | 64/100 | 20/20 |
| Schema-SQL | 73/100 | 68/100 | 20/20 |
| Full-Agent | 77/100 | 73/100 | 20/20 |
| No-Repair | 75/100 | 71/100 | 20/20 |
| No-Schema-Retrieval | 76/100 | 71/100 | 20/20 |

完整 Agent 的常规误拒为 5/100，可答性通过 3/3。按完整用量记录，完整 Agent 的平均输入 Token 为 2,827.10（94 题），关闭 Schema 检索组为 5,179.89（93 题），相差 45.4%。[汇总数据](benchmarks/results/remote-v3-summary.csv) · [冻结题集](benchmarks/synth_v1/manifest.json)

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 scripts/mcp_smoke.py
& $py -X utf8 scripts/benchmark.py run --mode fixture --output artifacts/p6/fixture
& $py -X utf8 -m pytest -q
~~~
