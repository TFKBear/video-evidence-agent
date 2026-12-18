# video-evidence-agent · 长视频证据分析 Agent

一个用 Python 从零实现的轻量长视频证据分析 Agent：输入带时间戳的语音转写与画面文字（JSON），面向某个分析目标完成**检索 → 规划 → 生成结论 → 确定性 Critic 证据校验**，输出带时间戳证据的 Markdown 报告，并用 SQLite 保存任务检查点。

v0.2 新增 **LangGraph StateGraph 引擎**：把原先手写的线性循环迁移为显式状态图（Planner / Executor / Critic / 人工复核节点 + 条件路由），用 LangGraph 的 `SqliteSaver` 按 `thread_id` 持久化统一任务状态，支持校验失败自动修订、最大重试上限、`interrupt()` 人工复核，以及跨进程从 SQLite 恢复（`Command(resume=...)`）。原 v0.1 线性引擎保留为 `--engine legacy`，可逐项对照。

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-blue)
![DeepSeek](https://img.shields.io/badge/LLM-DeepSeek%20JSON%20Mode-4B6BFB)
![tests](https://img.shields.io/badge/tests-17%20passed%2C%201%20skipped-brightgreen)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

## 1. 核心链路

### 1.1 v0.2 LangGraph 引擎（默认）

```text
START → plan → execute → critic ─┬─ 通过 ──────────────────────────────────→ END（completed）
                                 ├─ 未通过且 attempt 未达 max_rounds ──────→ execute（带 Critic 错误反馈修订）
                                 └─ 未通过且 attempt 达 max_rounds ────────→ human_review（interrupt 挂起）
                                                                                ├─ resume accept → accepted_with_warnings → END
                                                                                └─ resume reject → rejected → END
```

| 节点 / 路由 | 作用 |
| --- | --- |
| `plan` | 调 DeepSeek JSON Mode 把目标拆成最多 3 个子任务；输出不合法时回退为单任务 |
| `execute` | 只读检索到的带时间戳片段输出 `summary` / `claims[].evidence[]` / `suggestions`；重试时把上一轮 Critic 错误写进修订提示 |
| `critic` | 确定性规则校验：结构完整、`segment_id` 在上下文内、`source` 合法、`quote` 逐字命中、`timestamp_ms` 落在片段内、claim 中数字被自身引文覆盖；不通过则产出错误列表 |
| `route_after_critic` | 条件边：通过即结束；失败且 `attempt` 等于 `max_rounds` 转 `human_review`；否则路由回 `execute` 重试 |
| `human_review` | 调用 `interrupt(payload)` 挂起图，payload 含 `task_id` / `goal` / `attempt` / `max_rounds` / `errors` / `summary` / `claims`；恢复后写入人工决定 |

统一状态 `AgentState`（`TypedDict`，全部节点共享并由 checkpointer 持久化）：`title`、`goal`、`task_id`、`plan`、`context_text`、`context_segments`、`scores`、`top_chunk_ids`、`context_chunk_ids`、`feedback`、`attempt`、`max_rounds`、`result`、`critique`、`status`、`review`。

状态机取值：`new` → `planned` → `reviewing` → `retrying`（未通过待修订）或 `completed`；达上限时挂起为 `pending_review`，人工恢复后为 `accepted_with_warnings` 或 `rejected`。

### 1.2 v0.1 线性引擎（`--engine legacy`，保留对照）

```text
结构化输入 JSON（segments: id / start_ms / end_ms / asr / ocr[]）
        │
        ▼
时间分块（默认 120s 或 300s 一块）→ 词面相关性打分（CJK bigram + ASCII token）
        │  检索命中 TopK 块 + 相邻块扩展（左右各 1 块，去重保序）
        ▼
Planner（DeepSeek JSON Mode，拆 ≤3 个子任务）
        ▼
Executor（只读检索到的带时间戳片段，输出 summary / claims / evidence / suggestions）
        ▼
确定性 Critic：结构完整 + segment_id 在上下文内 + source 合法 + quote 逐字命中 + 数字被引文覆盖
        │ 不通过：把错误列表反馈给下一轮（default 最多 2 轮）；到上限仍保留警告
        ▼
Markdown 报告（带 `[s3 · ASR] "原文"` 证据）+ SQLite Checkpoint（二次运行直接复用已完成结果）
```

### 1.3 检索与证据校验（两个引擎共用）

- **检索**：`chunking.py` 按 `start_ms // chunk_ms` 分桶；`retrieval.py` 用查询词覆盖度与词频打分取 TopK；`neighbor_radius=1` 把命中块的左右相邻时间块一并加入上下文（去重、按时间排序、有界）。
- **确定性 Critic**：`evidence.py` 做 NFKC 与空白归一后逐字匹配；`ASR+OCR` 以 `" / "` 分隔两段原文；claim 里出现的数字必须在它自己的 evidence 引文中出现；不通过返回 `errors` 列表与 `checked_claims` 计数。它是规则校验器，不做开放语义蕴含判断，也不假装是多智能体。

## 2. LangGraph 检查点、中断与恢复

- 图通过 `build_video_graph(llm, max_rounds).compile(checkpointer=SqliteSaver(conn))` 编译；`sqlite3.connect(db_path, check_same_thread=False)`，默认库 `outputs/langgraph_checkpoints.db`（与 v0.1 的 `outputs/checkpoints.db` 表结构不同，CLI 会拒绝把 LangGraph 检查点写进旧 schema 的库）。
- `thread_id` = 任务编号 = `sha256(engine + 输入 + goal + chunk_ms + top_k + neighbor_radius + max_rounds)[:16]`；同一输入与配置得到同一线程，直接复用终态。
- 每次节点更新写入 `checkpoints` / `writes` 表；`graph.get_state(config)` 返回 `values`、`next`、`interrupts`，可查当前挂起节点与待复核 payload。
- 达最大重试仍不通过时，`human_review` 节点的 `interrupt(payload)` 让 `invoke` 正常返回 `__interrupt__`，线程停在挂起点；进程退出不影响后续恢复。
- 恢复：`python -m video_agent review --db ... --task-id ... --decision accept|reject --note "..." --report ...` 内部执行 `graph.invoke(Command(resume={"decision": ..., "note": ...}), config)`。只重跑 `human_review` 节点本身（由 `interrupt` 返回恢复值），`plan` / `execute` / `critic` 不会重放，也不会再调用模型。
- 已完成任务的重复执行直接命中终态检查点：`from_checkpoint=True`、`llm_calls=0`、`total_tokens=0`。

## 3. 设计取舍与边界（结合本机情况）

| 重型全栈方案 | 本项目 | 原因 / 边界 |
| --- | --- | --- |
| RocketMQ 异步消费 | CLI 同步执行 | 单机单用户，不引入 MQ；保留"提交—执行—报告"边界 |
| MySQL 业务库与检查点 | SQLite（`outputs/langgraph_checkpoints.db` / `outputs/checkpoints.db`） | 本机可零配置运行，便于复现与测试 |
| MinIO 对象存储 | 本地 JSON 输入文件 | 不处理原始视频上传；输入为转写/OCR 结构化数据 |
| FFmpeg + ASR + 关键帧 OCR | 直接读取 `asr` 与 `ocr[]` 侧文件（结构化输入） | 本机无 ASR 服务/OCR 语言包；把"多模态解析"替换为可替换适配层，保留统一时序片段模型 |
| Qdrant + Embedding 混合检索 | CJK bigram/ASCII token 词面打分 + 相邻块扩展 | 无向量服务；检索是词面召回，不是语义向量召回 |
| Spring Boot + Vue 3 + SSE | Python CLI + Markdown 报告 | 聚焦 Agent 核心链路；前端/SSE 未实现 |
| LLM Critic + 规则校验 | **确定性规则 Critic**（结构 + 证据/数字） | 少一次模型调用、可控可测；语义蕴含由规则近似，保守不夸大 |
| 多模式（GENERAL/LEARNING/REVIEW/CREATION） | 单目标分析 | 先跑通主链路；模式扩展留作下一步 |
| 手写 Agent 循环 / 自定义检查点 | **LangGraph StateGraph + SqliteSaver**（v0.2） | 状态图、条件路由、interrupt/resume 直接复用 LangGraph 运行时；旧 `agent.py` 保留可对照 |

## 4. 功能清单

- **LangGraph 状态图**（`graph_agent.py`）：`plan → execute → critic` 节点 + `route_after_critic` 条件边 + `human_review` 中断节点；统一 `AgentState`。
- **检查点与恢复**：`SqliteSaver` 按 `thread_id` 持久化；`interrupt()` 挂起；`Command(resume=...)` 恢复；终态幂等复用。
- **DeepSeek JSON Mode 接入**：`DeepSeekClient.chat_json`，`response_format={"type":"json_object"}`；对 408/429/5xx 与网络异常做有限重试（默认 3 次、退避 1s/2s），4xx 永久错误直接失败；统计调用次数与 token。
- **Planner**：把目标拆成最多 3 个子任务；输出不合法时回退为单任务。
- **Executor**：严格限制只能使用提供的片段；输出 `summary` / `claims[].text` / `claims[].evidence[]` / `suggestions`。
- **确定性 Critic**：`evidence.py` — 每条 claim 至少 1 条 evidence；`segment_id` 必须在本次检索上下文内；`source` 只能是 `ASR` / `OCR` / `ASR+OCR`；`quote` 必须逐字出现在对应来源（NFKC 与空白归一）；`ASR+OCR` 用 `" / "` 分隔两段原文；带 `timestamp_ms` 时必须落在 `[start_ms, end_ms)`；claim 里的数字必须出现在自己的 evidence 引文里；未通过的 errors 作为下一轮 Executor 的修订反馈；达到 `max_rounds` 仍不通过：LangGraph 引擎转 `human_review`，legacy 引擎保留警告。
- **检索与相邻扩展**：词面打分取 TopK；`neighbor_radius=1` 时加入左右相邻时间块（去重、按时间排序、有界）。
- **报告**：`report.py` — 标题、目标、任务 ID、轮次、是否检查点复用、编排引擎与任务状态（LangGraph 引擎）、人工复核决定、审核结果、摘要、逐条结论与引文、建议、审核 warnings、上下文片段列表。
- **文本时间分块**：`chunking.py` — 按 `start_ms // chunk_ms` 分桶，桶内拼 ASR 与 OCR 文本；摘要为原文摘录（不是 LLM 摘要）。

## 5. 快速开始

环境：Python 3.13，依赖 `requests`、`langgraph`、`langgraph-checkpoint-sqlite`、`pytest`（见 `requirements.txt` / `pyproject.toml`）。

```powershell
git clone https://github.com/TFKBear/video-evidence-agent.git
cd video-evidence-agent
pip install -r requirements.txt
$env:DEEPSEEK_API_KEY = "你的 DeepSeek API Key"   # 不要写进仓库
$env:PYTHONPATH = "src"
# 默认 LangGraph 引擎
python -m video_agent analyze `
  --input data/demo_binary_search.json `
  --goal "总结二分查找的前提、步骤、复杂度和常见错误" `
  --db outputs/langgraph_checkpoints.db `
  --report outputs/langgraph_demo_report.md `
  --chunk-seconds 120 --top-k 3 --neighbor-radius 1 --max-rounds 2
```

再次执行同一命令会命中终态检查点：`from_checkpoint=True`、`llm_calls=0`。要重新调用模型，删除/更换 `--db` 或修改输入/目标/参数。

当任务达到 `max_rounds` 仍未通过 Critic 时，命令输出 `status=pending_review` 与待复核错误；按提示人工复核：

```powershell
python -m video_agent review --db outputs/langgraph_checkpoints.db --task-id <任务编号> `
  --decision accept --note "人工确认保留警告" --report outputs/langgraph_review_report.md
# 或 --decision reject 退回（status=rejected）
```

旧线性引擎可随时对照：

```powershell
python -m video_agent analyze --engine legacy `
  --input data/demo_binary_search.json `
  --goal "总结二分查找的前提、步骤、复杂度和常见错误" `
  --db outputs/checkpoints.db --report outputs/demo_report.md
```

## 6. 实际运行结果

### 6.1 v0.1（2026-12-16，真实 DeepSeek）

| 项 | 结果 |
| --- | --- |
| 输入 | `data/demo_binary_search.json`（7 个时序片段，二分查找小课；ASR 与 OCR 文本为自造测试夹具） |
| 目标 | 总结二分查找的前提、步骤、复杂度和常见错误 |
| 首次运行 | `task_id=34ef2d460521e928 rounds=1 passed=True from_checkpoint=False claims=5 llm_calls=2 total_tokens=1716` |
| 报告 | `outputs/demo_report.md`：5 条 claim 全部通过确定性 Critic；检索命中块 `c2,c1,c0`，进入上下文块 `c0,c1,c2,c3` |
| 第二次运行（同 DB） | `task_id=34ef2d460521e928 rounds=1 passed=True from_checkpoint=True llm_calls=0 total_tokens=0` |
| 单元测试（不调 API） | 10 passed（retrieval / evidence / agent flow / checkpoint） |
| 集成测试（真实 DeepSeek） | 1 passed（planner + executor 实际调用） |
| 全套 | `11 passed in 2.96s`（结果保存在 `outputs/test_result.txt`） |

> 说明：LLM 输出具有随机性，以上为 2026-12-16 本次使用 `deepseek-chat` 的实际结果；不同时间/模型版本可能给出不同条数或措辞，Critic 通过与否以运行为准。

### 6.2 v0.2（2026-12-18，LangGraph 引擎，本地实测）

本机本轮未配置 `DEEPSEEK_API_KEY`，因此用仓库内 `scripts/mock_deepseek_server.py` 起一个 OpenAI Chat Completions 兼容的本地 HTTP 服务，**真实走完** CLI → `DeepSeekClient`（requests）→ LangGraph StateGraph 节点 → 确定性 Critic → `SqliteSaver` → Markdown 报告的整条链路；模型返回内容为脚本化样例（每次 usage 记 90 tokens），用于验证编排/路由/恢复，不代表模型质量。真实模型集成测试保留在 `tests/test_integration_deepseek.py`，配置 key 后照常运行。命令输出摘要见 `outputs/langgraph_run_log.txt`。

| 场景 | 命令要点 | 结果 |
| --- | --- | --- |
| 一次通过（happy） | LangGraph 引擎，临时库，mock `--mode happy` | `status=completed rounds=1 llm_calls=2 total_tokens=180 claims=2` |
| Critic 失败后带反馈重试 | `--db outputs/langgraph_checkpoints.db --report outputs/langgraph_demo_report.md`，mock `--mode retry`（第 1 轮 Executor 引文不实，第 2 轮收到 Critic 反馈后改正） | `task_id=f027ff81c1fea6c4 status=completed rounds=2 llm_calls=3 total_tokens=270 claims=2`；报告 `outputs/langgraph_demo_report.md` 标注 LangGraph StateGraph，2 条 claim 通过审核 |
| 同任务再次执行 | 同输入/目标/配置/DB 重跑 | `from_checkpoint=True llm_calls=0 total_tokens=0`，直接读终态检查点 |
| 达重试上限转人工复核 | `--db outputs/langgraph_review.db`，mock `--mode exhausted`（两轮 Executor 均引文不实） | `task_id=f027ff81c1fea6c4 status=pending_review rounds=2 llm_calls=3`；`review_pending`，warning `claim #1: segment s3: quote not found verbatim in ASR text`；不写最终报告 |
| 人工复核恢复 | `review --db outputs/langgraph_review.db --task-id f027ff81c1fea6c4 --decision accept --note "人工确认保留警告" --report outputs/langgraph_review_report.md` | `status=accepted_with_warnings rounds=2 review=accept`；报告 `outputs/langgraph_review_report.md` 标注人工复核接受并保留警告；恢复过程无新增模型调用 |
| legacy 兼容对照 | `--engine legacy` 对同一 retry mock | `rounds=2 passed=True from_checkpoint=False claims=2 llm_calls=3` |

语义校验：`outputs/langgraph_checkpoints.db` 中 `checkpoints` 表有该 thread 的完整节点状态；`outputs/langgraph_review.db` 中线程在 `human_review` 处挂起，由独立进程 `review` 命令恢复。

## 7. 测试

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"   # 避免本机第三方 pytest 插件告警
$env:PYTHONPATH = "src"
python -m pytest -q -p no:cacheprovider tests                  # 17 passed, 1 skipped（未设 key 时）
$env:DEEPSEEK_API_KEY = "你的 key"
python -m pytest -q -p no:cacheprovider tests                  # 18 passed（含真实 API 集成）
```

- `tests/test_retrieval.py`：分块归属、相关性排序、相邻扩展去重/边界、片段还原。
- `tests/test_evidence.py`：ASR/OCR/ASR+OCR 引文、来源/片段/时间戳校验、数字覆盖。
- `tests/test_agent_flow.py`：legacy 引擎 —— 第一轮失败→带反馈重试→通过；达到上限保留警告；检查点复用不调模型；空目标拒绝。
- `tests/test_graph_agent.py`：LangGraph 引擎 —— 7 条：首个节点轮次通过即 `completed` 且 SQLite 有检查点行；失败→反馈重试→通过（`rounds=2`、`llm_calls=3`）；两轮失败→`interrupt` 挂起为 `pending_review`，`resume accept` 得 `accepted_with_warnings` 且不再调模型；挂起后换新的 Agent 实例（模拟进程重启）仍能从同一 DB `resume reject` 得 `rejected`，`llm_calls=0`；终态检查点复用（`from_checkpoint=True`、`llm_calls=0`）；空目标与未知线程/非法决定被拒绝且不产生模型调用。
- `tests/test_integration_deepseek.py`：真实 DeepSeek 端到端（无 `DEEPSEEK_API_KEY` 时 skipped）。

本轮结果：`17 passed, 1 skipped in 2.75s`（记录在 `outputs/langgraph_test_result.txt`）。

## 8. 目录结构

```text
video-evidence-agent/
├── data/demo_binary_search.json     # 演示用时序片段夹具（自造）
├── outputs/
│   ├── demo_report.md               # v0.1 真实 DeepSeek 运行生成的报告
│   ├── checkpoints.db               # v0.1 SQLite 检查点
│   ├── test_result.txt              # v0.1 pytest 输出摘要（11 passed）
│   ├── langgraph_demo_report.md     # v0.2 实测报告（失败→反馈重试→通过）
│   ├── langgraph_checkpoints.db     # v0.2 LangGraph SqliteSaver 检查点
│   ├── langgraph_review_report.md   # v0.2 实测报告（超限→人工复核接受，保留警告）
│   ├── langgraph_review.db          # v0.2 挂起/恢复演示检查点
│   ├── langgraph_test_result.txt    # v0.2 pytest 输出摘要
│   └── langgraph_run_log.txt        # v0.2 各路径命令输出摘要
├── scripts/mock_deepseek_server.py  # 本地 OpenAI 兼容 stub（无 key 时离线验证，可重复）
├── src/video_agent/
│   ├── models.py                    # Segment / Chunk / VideoContext
│   ├── context.py                   # JSON 读取与校验
│   ├── chunking.py                  # 时间分块
│   ├── retrieval.py                 # 词面打分 + 相邻块扩展
│   ├── prompts.py                   # System / Planner / Executor prompts
│   ├── llm.py                       # DeepSeek JSON client（重试、统计）
│   ├── evidence.py                  # 确定性 Critic / 证据校验
│   ├── checkpoint.py                # v0.1 SQLite 检查点
│   ├── agent.py                     # v0.1 线性 Planner→Executor→Critic 编排（legacy）
│   ├── graph_agent.py               # v0.2 LangGraph StateGraph + SqliteSaver + interrupt/resume
│   ├── report.py                    # Markdown 报告
│   └── cli.py / __main__.py         # analyze（--engine langgraph|legacy）与 review 子命令
└── tests/                           # pytest 单元与真实 API 集成测试
```

## 9. 边界与下一步

**当前边界（面试别夸大）**：
- 输入是结构化的转写/OCR 文本 JSON，不是原始视频自动解析；检索是词面得分不是向量语义检索；Critic 用确定性规则，不做开放语义蕴含判断，也不是多智能体。
- LangGraph 引擎的状态机覆盖「一轮通过 / 失败反馈重试 / 达上限转人工复核 / 恢复接受或退回 / 终态复用」；人工复核只有接受或退回两种决定，不支持在复核节点内再改写 claim 或追加工具调用。
- 单进程 CLI，未做 Web 界面、并发、对象存储、消息队列或权限；没有真实用户与线上指标。
- 2026-12-18 的 v0.2 链路实测由本地脚本化 mock 模型响应驱动（本机无 key）；真实 DeepSeek 的 v0.1 基线结果来自 2026-12-16，模型输出有随机性。配置 `DEEPSEEK_API_KEY` 后重跑 `tests/test_integration_deepseek.py` 与 CLI 即可得到真实模型下的 v0.2 数据。

**下一步可做**：
1. 配置真实 key 重跑 v0.2，记录实际 tokens 与首轮通过率；对比 legacy 与 LangGraph 两引擎在同一批输入上的重试/恢复差异。
2. 接入语音适配器（本地 faster-whisper 或云 ASR）与 OCR 适配器，从真实视频生成同一份 `segments` JSON。
3. 增加语义向量召回（如本地 BGE/ONNX）并与词面得分融合，用带跨块证据的问题集做召回评测。
4. 用 FastAPI + SSE 提供任务提交/进度推送/报告页面，把 `interrupt` 待复核线程接到人工审批界面。
5. 多模式（通用/学习/审查/创作）Profile 与对应 Critic 规则；人工复核支持按 claim 维度退回与附修改说明。

## 10. 致谢与许可

- 本项目使用 [DeepSeek](https://www.deepseek.com/) Chat Completions API（JSON Mode）；v0.2 状态图运行时为 [LangGraph](https://github.com/langchain-ai/langgraph)。
- 本项目以 MIT License 发布，见 [LICENSE](LICENSE)。
