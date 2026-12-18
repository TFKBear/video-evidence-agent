"""CLI for queued analysis. Import Redis only for queue subcommands."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def add_commands(subparsers, default_goal: str) -> None:
    submit = subparsers.add_parser("submit", help="queue a LangGraph job and return its id")
    submit.add_argument("--input", required=True)
    submit.add_argument("--goal", default=default_goal)
    submit.add_argument("--model", default=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"))
    submit.add_argument("--chunk-seconds", type=int, default=120)
    submit.add_argument("--top-k", type=int, default=3)
    submit.add_argument("--neighbor-radius", type=int, default=1)
    submit.add_argument("--max-rounds", type=int, default=2, help="maximum answer generation rounds")
    submit.add_argument("--max-attempts", type=int, default=3, help="worker attempts including the first")
    worker = subparsers.add_parser("worker", help="consume due jobs")
    worker.add_argument("--once", action="store_true", help="try one due job, then exit")
    for name in ("status", "retry", "decide"):
        parser = subparsers.add_parser(name, help=f"{name} for a queue job")
        parser.add_argument("job_id")
        if name == "decide":
            parser.add_argument("--decision", choices=("accept", "reject"), required=True)
            parser.add_argument("--note", default="")


def _print(info: dict) -> None:
    print(json.dumps(info, ensure_ascii=False), flush=True)


def run_queue(args: argparse.Namespace) -> int:
    from filelock import Timeout
    from redis import Redis
    from redis.exceptions import RedisError

    from .context import load_context
    from .job_queue import DEFAULT_DIR, DEFAULT_URL, JobQueue

    try:
        with Redis.from_url(os.getenv("VIDEO_REDIS_URL", DEFAULT_URL), decode_responses=True,
                            socket_connect_timeout=3, socket_timeout=5) as db:
            queue = JobQueue(db, Path(os.getenv("VIDEO_QUEUE_DIR", DEFAULT_DIR)))
            if args.command == "submit":
                options = vars(args).copy()
                options.pop("command")
                _print(queue.submit(load_context(options.pop("input")), **options))
            elif args.command == "worker":
                if not os.getenv("DEEPSEEK_API_KEY"):
                    raise ValueError("worker requires DEEPSEEK_API_KEY or the local mock configuration")
                while True:
                    item = queue.work_once()
                    if item:
                        _print(item)
                    if args.once:
                        if not item:
                            _print({"status": "idle"})
                        return int(bool(item and item["status"] == "failed"))
                    if not item:
                        time.sleep(0.5)
            elif args.command == "status":
                _print(queue.status(args.job_id))
            elif args.command == "retry":
                _print(queue.retry(args.job_id))
            elif args.command == "decide":
                _print(queue.decide(args.job_id, args.decision, args.note))
        return 0
    except KeyboardInterrupt:
        return 130
    except RedisError as exc:
        print(f"Redis {type(exc).__name__}: check VIDEO_REDIS_URL and the queue service", file=sys.stderr)
    except (ValueError, OSError, Timeout, KeyError, TypeError) as exc:
        print(f"Queue error: {exc}", file=sys.stderr)
    return 2
