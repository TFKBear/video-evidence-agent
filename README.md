# video-evidence-agent · 长视频证据分析 Agent

一个用 Python 从零实现的轻量长视频证据分析 Agent：输入带时间戳的语音转写与画面文字（JSON），面向某个分析目标完成**检索 → 规划 → 生成结论 → 确定性 Critic 证据校验**，输出带时间戳证据的 Markdown 报告，并用 SQLite 保存任务检查点。

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB)
![DeepSeek](https://img.shields.io/badge/LLM-DeepSeek%20JSON%20Mode-4B6BFB)
![tests](https://img.shields.io/badge/tests-11%20passed-brightgreen)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

## 1. 核心链路

```text
结构化输入 JSON（segments: id / start_ms / end_ms / asr / ocr[]）
        │
        ▼
时间分块（默认 120s 或 300s 一块）→ 词面相关性打分（CJK bigram + ASCII token）
        │  检索命中 TopK 块 + 相邻块扩展（左右各 1 块，去重保序）
        ▼
Planner（DeepSeek JSON Mode，拆 ≤3 个子任务）
        │
        ▼
Executor（只读检索到的带时间戳片段，输出 summary / claims / evidence / suggestions）
        │
        ▼
确定性 Critic：结构完整 + segment_id 在上下文内 + source 合法 + quote 逐字命中 + 数字被引文覆盖
        │ 不通过：把错误列表反馈给下一轮（最多 2 轮）；到上限仍保留警告
        ▼
Markdown 报告（带 `[s3 · ASR] "原文"` 证据）+ SQLite Checkpoint（二次运行直接复用）
```

## 2. 设计取舍与边界（结合本机情况）

| 重型全栈方案 | 本项目 | 原因 / 边界 |
|---|---|---|
| RocketMQ 异步消费 | CLI 同步执行 | 单机单用户，不引入 MQ；保留"提交—执行—报告"边界 |
| MySQL 业务库与检查点 | SQLite（`outputs/checkpoints.db`） | 本机可零配置运行，便于复现与测试 |
| MinIO 对象存储 | 本地 JSON 输入文件 | 不处理原始视频上传；输入为转写/OCR 结构化数据 |
| FFmpeg + ASR + 关键帧 OCR | 直接读取 `asr` 与 `ocr[]` 侧文件（结构化输入） | 本机无 ASR 服务/OCR 语言包；把"多模态解析"替换为可替换适配层，保留统一时序片段模型 |
| Qdrant + Embedding 混合检索 | CJK bigram/ASCII token 词面打分 + 相邻块扩展 | 无向量服务；检索是词面召回，不是语义向量召回 |
| Spring Boot + Vue 3 + SSE | Python CLI + Markdown 报告 | 聚焦 Agent 核心链路；前端/SSE 未实现 |
| LLM Critic + 规则校验 | **确定性规则 Critic**（结构 + 证据/数字） | 少一次模型调用、可控可测；语义蕴含由规则近似，保守不夸大 |
| 多模式（GENERAL/LEARNING/REVIEW/CREATION） | 单目标分析 | 先跑通主链路；模式扩展留作下一步 |

## 3. 功能清单

- **DeepSeek JSON Mode 接入**：`DeepSeekClient.chat_json`，`response_format={"type":"json_object"}`；对 408/429/5xx 与网络异常做有限重试（默认 3 次、退避 1s/2s），4xx 永久错误直接失败；统计调用次数与 token。
- **Planner**：把目标拆成最多 3 个子任务；输出不合法时回退为单任务。
- **Executor**：严格限制只能使用提供的片段；输出 `summary` / `claims[].text` / `claims[].evidence[]` / `suggestions`。
- **确定性 Critic**：`evidence.py`
  - 每条 claim 至少 1 条 evidence；
  - evidence 的 `segment_id` 必须在本次检索上下文内；
  - `source` 只能是 `ASR` / `OCR` / `ASR+OCR`；
  - `quote` 必须逐字出现在对应来源（做 NFKC 与空白归一化）；`ASR+OCR` 用 `" / "` 分隔两段原文；
  - 若带 `timestamp_ms`，必须落在片段 `[start_ms, end_ms)` 内；
  - claim 里的数字必须出现在它自己的 evidence 引文里；
  - 未通过的 errors 会作为下一轮 Executor 的修订反馈；达到 `max_rounds` 仍不通过则保留警告而不是丢弃结果。
- **检索与相邻扩展**：`retrieval.py` — 词面打分取 TopK；`neighbor_radius=1` 时把命中块的左右相邻时间块也加入上下文（去重、按时间排序、有界），用户侧没有单独的搜索接口。
- **检查点**：`checkpoint.py` — 任务 ID = `sha256(输入 + goal + chunk_ms + top_k + neighbor_radius + max_rounds)[:16]`；每轮后写 `in_progress`，结束写 `completed`；再次运行同任务直接复用已完成结果，不再调用模型。
- **报告**：`report.py` — 标题、目标、任务 ID、轮次、是否检查点复用、审核结果、摘要、逐条结论与引文、建议、审核 warnings、上下文片段列表。
- **文本时间分块**：`chunking.py` — 按 `start_ms // chunk_ms` 分桶，桶内拼 ASR 与 OCR 文本；摘要为原文摘录（不是 LLM 摘要）。

## 4. 快速开始

环境：Python 3.13，依赖 `requests`、`pytest`（见 `requirements.txt`）。

```powershell
git clone https://github.com/TFKBear/video-evidence-agent.git
cd video-evidence-agent
pip install -r requirements.txt
$env:DEEPSEEK_API_KEY = "你的 DeepSeek API Key"   # 不要写进仓库
$env:PYTHONPATH = "src"
python -m video_agent analyze `
  --input data/demo_binary_search.json `
  --goal "总结二分查找的前提、步骤、复杂度和常见错误" `
  --db outputs/checkpoints.db `
  --report outputs/demo_report.md `
  --chunk-seconds 120 --top-k 3 --neighbor-radius 1 --max-rounds 2
```

再次执行同一命令会命中检查点：`from_checkpoint=True`、`llm_calls=0`。要重新调用模型，删除/更换 `--db` 或修改输入/目标/参数。

## 5. 实际运行结果（2026-12-16，本机）

| 项 | 结果 |
|---|---|
| 输入 | `data/demo_binary_search.json`（7 个时序片段，二分查找小课；ASR 与 OCR 文本为自造测试夹具） |
| 目标 | 总结二分查找的前提、步骤、复杂度和常见错误 |
| 首次运行 | `task_id=34ef2d460521e928 rounds=1 passed=True from_checkpoint=False claims=5 llm_calls=2 total_tokens=1716` |
| 报告 | `outputs/demo_report.md`：5 条 claim 全部通过确定性 Critic；检索命中块 `c2,c1,c0`，进入上下文块 `c0,c1,c2,c3` |
| 第二次运行（同 DB） | `task_id=34ef2d460521e928 rounds=1 passed=True from_checkpoint=True llm_calls=0 total_tokens=0` |
| 单元测试（不调 API） | 10 passed（retrieval / evidence / agent flow / checkpoint） |
| 集成测试（真实 DeepSeek） | 1 passed（planner + executor 实际调用；断言 critique.passed、claims≥2、calls≥2、tokens>0） |
| 全套 | `11 passed in 2.96s`（结果保存在 `outputs/test_result.txt`） |

> 说明：LLM 输出具有随机性，以上为 2026-12-16 本次使用 `deepseek-chat` 的实际结果；不同时间/模型版本可能给出不同条数或措辞，Critic 通过与否以运行为准。复跑请以真实输出为准，不要把本次 5 claims / 1716 tokens 当作稳定指标。

## 6. 测试

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"   # 避免本机第三方 pytest 插件告警
$env:PYTHONPATH = "src"
python -m pytest -q -p no:cacheprovider tests                  # 10 passed, 1 skipped（未设 key 时）
$env:DEEPSEEK_API_KEY = "你的 key"
python -m pytest -q -p no:cacheprovider tests                  # 11 passed（含真实 API 集成）
```

- `tests/test_retrieval.py`：分块归属、相关性排序、相邻扩展去重/边界、片段还原。
- `tests/test_evidence.py`：ASR/OCR/ASR+OCR 引文、来源/片段/时间戳校验、数字覆盖。
- `tests/test_agent_flow.py`：第一轮失败→带反馈重试→通过；达到上限保留警告；检查点复用不调模型；空目标拒绝。
- `tests/test_integration_deepseek.py`：真实 DeepSeek 端到端（无 `DEEPSEEK_API_KEY` 时 skipped）。

## 7. 目录结构

```text
video-evidence-agent/
├── data/demo_binary_search.json     # 演示用时序片段夹具（自造）
├── outputs/
│   ├── demo_report.md               # 真实 DeepSeek 运行生成的报告
│   ├── checkpoints.db               # SQLite 检查点（本地生成）
│   └── test_result.txt              # 最后一次 pytest 输出摘要
├── src/video_agent/
│   ├── models.py                    # Segment / Chunk / VideoContext
│   ├── context.py                   # JSON 读取与校验
│   ├── chunking.py                  # 时间分块
│   ├── retrieval.py                 # 词面打分 + 相邻块扩展
│   ├── prompts.py                   # System / Planner / Executor prompts
│   ├── llm.py                       # DeepSeek JSON client（重试、统计）
│   ├── evidence.py                  # 确定性 Critic / 证据校验
│   ├── checkpoint.py                # SQLite 检查点
│   ├── agent.py                     # Planner→Executor→Critic 编排
│   ├── report.py                    # Markdown 报告
│   └── cli.py / __main__.py         # 命令行入口
└── tests/                           # pytest 单元与真实 API 集成测试
```

## 8. 边界与下一步

**当前边界（面试别夸大）**：输入是结构化的转写/OCR 文本 JSON，不是原始视频自动解析；检索是词面得分不是向量语义检索；Critic 用确定性规则，不做开放语义蕴含判断；单进程 CLI，未做 Web 界面、并发、对象存储、消息队列或权限；没有真实用户与线上指标。

**下一步可做**：
1. 接入语音适配器（本地 faster-whisper 或云 ASR）与 OCR 适配器，从真实视频生成同一份 `segments` JSON；
2. 增加语义向量召回（如本地 BGE/ONNX）并与词面得分融合，用带跨块证据的问题集做召回评测；
3. 用 FastAPI + SSE 提供任务提交/进度推送/报告页面；
4. 多模式（通用/学习/审查/创作）Profile 与对应 Critic 规则；
5. 把检查点扩展为可从中断轮次恢复（目前已完成任务幂等复用，未复用进行中状态）。

## 9. 致谢与许可

- 本项目使用 [DeepSeek](https://www.deepseek.com/) Chat Completions API（JSON Mode）。
- 本项目以 MIT License 发布，见 [LICENSE](LICENSE)。
