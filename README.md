# Video Evidence Agent · 长视频证据分析

**从一个问题出发，把回答里的每条结论追溯到视频原文和时间段。**

例如，复习二分查找时，输入“算法的复杂度是多少？”，可以在报告中查到这段依据：

| 结论 | 视频时段 | 语音转写（ASR） | 画面文字（OCR） |
| --- | --- | --- | --- |
| 时间复杂度为 `O(log n)`，空间复杂度为 `O(1)` | `04:05–05:00` · `s5` | 二分查找的时间复杂度是 O(log n)，空间复杂度是 O(1)。 | 时间复杂度 O(log n) |

[查看课程样例输入](data/demo_binary_search.json) · [阅读完整报告](outputs/demo_report.md) · [查看人工复核示例](outputs/langgraph_review_report.md) · [异步队列操作指南](QUEUE.md)

这是一个 Python 命令行项目。它接收**带时间戳的转写和画面文字 JSON**，输出 Markdown 报告。视频解码、语音转写和 OCR 由上游工具完成。仓库中的课程片段是为演示构造的样例。

## 快速体验

需要 Python 3.10 或更高版本。以下命令从仓库根目录运行。

```bash
git clone https://github.com/TFKBear/video-evidence-agent.git
cd video-evidence-agent
python -m venv .venv
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m video_agent --help
```

**macOS / Linux**

```bash
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m video_agent --help
```

下文的 `python` 指虚拟环境中的解释器。PowerShell 可先执行 `$env:Path = "$PWD\.venv\Scripts;$env:Path"`，或将 `python` 替换为 `.\.venv\Scripts\python.exe`。

### 方式一：本地演示，使用模拟模型回复

安装 Docker Compose 并启动 Docker 后执行：

```bash
docker compose -f compose.queue.yaml up -d --wait
python scripts/queue_demo.py
docker compose -f compose.queue.yaml stop
```

演示使用本地 Redis、真实的 LangGraph 和 SQLite，以及一个脚本化的 HTTP 模型服务。它会依次检查：

1. 重复请求复用同一任务；模拟 HTTP 503 后，后台任务按计划重试并生成报告。
2. 引文校验达到轮次上限后暂停，由另一个进程提交人工复核结果。
3. 终止演示脚本自己启动的测试 Worker，新进程接手该任务。

预期看到三行 `PASS`，报告保存在 `outputs/queue-demo/` 对应的运行目录。只想体验单条分析时，可运行 `python scripts/mock_deepseek_server.py --mode retry`，按下文的同步命令连接本地服务。模拟响应验证的是控制流程，不能衡量真实模型的回答质量。

### 方式二：分析自己的转写文件

在当前终端设置 `DEEPSEEK_API_KEY`。可选变量 `DEEPSEEK_MODEL` 和 `DEEPSEEK_BASE_URL` 用于选择模型与兼容端点。同步模式只需 Python 和 SQLite。

```bash
python -m video_agent analyze --input data/demo_binary_search.json --goal "总结二分查找的前提、步骤、复杂度和常见错误" --report outputs/answer.md
```

如果使用上一节的本地服务，在**另一个终端**将 `DEEPSEEK_BASE_URL` 设为 `http://127.0.0.1:18765`，将 `DEEPSEEK_API_KEY` 设为占位值 `local-mock-only`，并给上面的命令追加 `--db outputs/mock.db`。模拟服务只针对随附课例。

如果输出 `status=pending_review`，先核对命令行显示的引文问题，再用同一数据库和实际的 `task_id` 复核。下面命令中的 `TASK_ID` 要替换为分析时打印的编号。

```bash
python -m video_agent review --db outputs/langgraph_checkpoints.db --task-id TASK_ID --decision accept --note "已核对原文，保留警告" --report outputs/answer.md
```

`accept` 保留原警告，状态为 `accepted_with_warnings`；`reject` 将任务标为 `rejected`。使用自定义 `--db` 时，复核也要指定该文件。

## 一条回答如何生成

```mermaid
flowchart TD
    A["ASR / OCR 时序文本 + 问题"] --> B["时间分块、检索、补全相邻片段"]
    B --> C["Planner：拆解分析目标"]
    C --> D["Executor：生成结论与引文"]
    D --> E{"Critic：逐条核对证据"}
    E -->|通过| F["Markdown 报告"]
    E -->|带错误反馈修订| D
    E -->|达到轮次上限| G["暂停并保存检查点"]
    G --> H["人工复核：保留警告或退回"]
    H --> F
```

| 设计 | 实现与取舍 |
| --- | --- |
| 片段检索 | 按时间分块，对查询词覆盖率和词频项分别赋予 0.75 和 0.25 的权重。选取相关块后扩展邻近块，去重并按时间重排。这里采用词项匹配。 |
| 任务编排 | LangGraph 管理规划、生成、校验、人工复核四个节点。规划节点将目标拆成最多三个问题；生成节点通过 DeepSeek JSON Mode 输出结论和证据。 |
| 引文核验 | Python 规则检查片段编号、ASR/OCR 来源、归一化后的引文、结论中的数字及可选时间戳。需修订时返回生成节点，沿用已有计划。 |
| 断点恢复 | SqliteSaver 按线程保存状态。程序重启后，未完成节点可以继续执行，挂起任务等待人工决定，已完成任务直接读取记录。 |

**核验的边界：** 引文确实存在，不等于结论一定能由引文推出。涉及因果、否定和条件的判断仍应对照原始视频复查。

### 输入格式与参数

```json
{
  "title": "数据结构基础课",
  "duration_ms": 420000,
  "segments": [
    {
      "id": "s5",
      "start_ms": 245000,
      "end_ms": 300000,
      "asr": "二分查找的时间复杂度是 O(log n)，空间复杂度是 O(1)。",
      "ocr": ["时间复杂度 O(log n)"]
    }
  ]
}
```

片段编号须唯一，时间单位为毫秒。报告以片段编号关联结论、引文和时间范围。

| 参数 | 默认值 | 用途 |
| --- | ---: | --- |
| `--chunk-seconds` | 120 | 每个时间块的长度 |
| `--top-k` | 3 | 初始命中的时间块数 |
| `--neighbor-radius` | 1 | 前后各扩展的相邻块数 |
| `--max-rounds` | 2 | 包括首次生成在内的最大生成轮数 |
| `--max-attempts` | 3 | 仅队列模式：包括首次执行在内的任务尝试次数 |

## 后台任务：Redis + SQLite

启动 Redis 后，配置好模型的终端运行 `python -m video_agent worker`。在另一终端提交任务：

```bash
python -m video_agent submit --input data/demo_binary_search.json
python -m video_agent status JOB_ID
```

将 `JOB_ID` 换成提交时返回的队列编号。完成后，`status` 显示报告路径。队列复核使用 `decide JOB_ID`，不是同步模式的 `review --task-id`。

- **任务去重**：规范化输入、目标、模型名和图参数生成 SHA-256 指纹；同一任务重复提交时复用原编号。
- **调度与重试**：Redis Hash 记录状态，有序集合记录下次领取时间。事务同步更新二者。临时请求故障触发退避重试，区别于引文校验驱动的内容修订。
- **并发与恢复**：同机 Worker 通过文件锁保护每个任务的 SQLite 和报告。任务在 Worker 意外退出后可重新投递；模型请求发出后、检查点写入前发生中断，可能产生重复调用。
- **数据位置**：Redis 保留调度元数据，原文、SQLite 和报告位于本地任务目录。调用外部模型时，检索出的文本会发送到所配置的端点。

当前面向**单机多进程**。更换模型服务或提示词做对照时，请使用独立的同步数据库或队列目录，避免复用先前的结果。详见 [QUEUE.md](QUEUE.md)。

## 测试与源码导航

```bash
python -m pytest -q -rs -k "not real_deepseek"
```

默认测试覆盖时间检索、证据核验、状态路由与恢复。启动 Redis 并设置 `VIDEO_AGENT_TEST_REDIS=redis://127.0.0.1:16389/13` 后可运行队列集成测试。真实模型测试需配置密钥，单独运行 `python -m pytest tests/test_integration_deepseek.py -q`，会调用付费接口。

| 想了解什么 | 源码 | 验证 |
| --- | --- | --- |
| 片段排序与邻域扩展 | [retrieval.py](src/video_agent/retrieval.py) | [检索测试](tests/test_retrieval.py) |
| 提示词与证据绑定 | [prompts.py](src/video_agent/prompts.py) · [evidence.py](src/video_agent/evidence.py) | [引文测试](tests/test_evidence.py) |
| 图编排和人工复核 | [graph_agent.py](src/video_agent/graph_agent.py) | [图测试](tests/test_graph_agent.py) · [恢复测试](tests/test_graph_restart.py) |
| 异步队列与任务去重 | [job_queue.py](src/video_agent/job_queue.py) · [queue_cli.py](src/video_agent/queue_cli.py) | [真实 Redis 测试](tests/test_job_queue.py) · [端到端演示](scripts/queue_demo.py) |

## 版本与许可

- **0.3.0**：Redis 队列、重复请求合并、故障重投与复核结果恢复。
- **0.2.0**：LangGraph 状态图、SQLite 检查点、人工复核。
- **0.1.0**：线性检索与生成流程，现可用 `analyze --engine legacy` 运行。旧引擎和状态图使用各自的数据库。

[MIT License](LICENSE)
