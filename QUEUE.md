# Redis 异步分析队列 · v0.3（单机多进程）

## 一键复现：无需模型密钥

在本项目根目录打开 PowerShell。Docker Desktop 需运行。按 [README](README.md) 安装后即可运行。首次使用也可以执行 `python -m venv .venv` 和 `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`。

```powershell
docker compose -f compose.queue.yaml up -d --wait
.\.venv\Scripts\python.exe scripts/queue_demo.py
```

脚本每次创建独立的 outputs/queue-demo 子目录，连接本机 Redis 第 14 库，仅模拟模型端 HTTP。脚本实际启动 CLI 子进程，模拟一次 HTTP 503，核查重复提交、失败重试、人工退回；最后结束自己启动的阻塞测试进程，等待重新投递，再由一个新进程接手。无需启动常驻 Worker；正常约一分钟。输出三组 PASS，以及示例产物目录。不会使用真实 API。

## 正式使用：启动和提交

每个 PowerShell 窗口都从同一项目根目录运行。日常任务默认使用本机 Redis 第 0 库，与上面的演示隔离。建议只对允许发送给所配置模型的材料使用真实调用。

窗口一：仅在需要实际分析时，为该进程配置自己的 DEEPSEEK_API_KEY 和需要的 DEEPSEEK_BASE_URL；不要写入仓库。Redis 服务须先按上面命令启动。

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m video_agent worker
```

窗口二：只负责提交、查状态、复核，不需要模型密钥。

```powershell
$env:PYTHONPATH = 'src'
$task = .\.venv\Scripts\python.exe -m video_agent submit --input data/demo_binary_search.json --goal '总结二分查找的前提、步骤、复杂度和常见错误' | ConvertFrom-Json
$id = $task.job_id
.\.venv\Scripts\python.exe -m video_agent status $id
```

- submit 接受 --model、--chunk-seconds、--top-k、--neighbor-radius、--max-rounds 和 --max-attempts。返回的 job_id 是队列编号，不是原来 review 命令中的 SQLite 线程号。可以提交不同视频；命令只等入队，不等模型回复。
- worker --once 只尝试领取一个到期任务。正式连续使用不要加 --once；Ctrl+C 退出。status 提供状态、执行次数，完成后有 report，待审核时有 draft。
- pending_review：先读本地 review.md，再执行 `.\.venv\Scripts\python.exe -m video_agent decide $id --decision reject --note '引文不符'`。accept 会保留警告，不改写成校验通过。decide 不再次调用模型。不要用同步 review 操作队列库。
- failed：排查错误类型和模型配置，修复后执行 `.\.venv\Scripts\python.exe -m video_agent retry $id`。不把接口原文、密钥写进 Redis。同步 analyze 和 review 依旧可用。
- 暂停此项目 Redis：`docker compose -f compose.queue.yaml stop`。下次 up 会沿用命名卷。不要把测试库当正式队列。

## 为什么这样设计

- **身份与去重**：规范化视频内容、目标、模型名和图参数一起做 SHA-256。输入路径和调度重试预算不改变内容身份。相同请求返回同一任务，包括运行中、待审和已完成任务；失败时显式 retry。不同模型服务或提示词版本应切换 VIDEO_QUEUE_DIR，以免错误复用同名模型的结果。
- **Redis**：Hash 保存状态，Sorted Set 按可领取时间排序。MULTI/EXEC 使状态与下次投递时间同步更新。首次领取前为 queued，执行为 running。模型连接异常或 503 等临时故障按 2、4、8 秒递增退避，上限 64 秒，默认总计 3 次尝试。永久错误直接 failed。引文不合格走图内修订而不是消息重投。Redis 端口 16389 仅本机，AOF 每秒同步，不承诺零丢失。
- **并发与接手**：所有进程使用相同本地目录；先按任务加 OS 文件锁，再复核投递时间。领取时同步设置 10 秒后可再检查，任务仍在执行时其他进程会跳过锁。进程退出自动释放锁；其他 Worker 到期可从 SQLite 断点接手。进程仍持锁但卡死时需人工排查。若耗尽预算会进入 failed。
- **恢复**：已完成节点从 SQLite 检查点恢复；中断在人工节点时禁止自动重新执行。复核决定已落库但报告写入被中断时，重试 decide 会补发第一次决定。报告用临时文件原子替换。模型请求已发出但尚未落库时可能重复调用，这是至少一次投递，不是严格恰好一次。
- **范围**：单机多进程，不是多机调度器。VIDEO_REDIS_URL、VIDEO_QUEUE_DIR 在同一队列的提交端与 Worker 必须一致。默认 outputs/queue 保存请求快照、SQLite、草稿和报告，Redis 只保留调度元数据。默认不自动清除历史，需要按本地保留策略管理目录与 Redis 数据。

## 测试

```powershell
$env:VIDEO_AGENT_TEST_REDIS = 'redis://127.0.0.1:16389/13'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
.\.venv\Scripts\python.exe -m pytest -q -rs -k 'not real_deepseek'
```

测试创建独立临时命名空间，仅清理自己创建的键。测试入口：tests/test_job_queue.py、tests/test_graph_restart.py。队列逻辑：src/video_agent/job_queue.py；CLI：queue_cli.py；状态图：graph_agent.py。
