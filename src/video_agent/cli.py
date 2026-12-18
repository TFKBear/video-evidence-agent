from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

from .agent import VideoAgent
from .checkpoint import CheckpointStore
from .context import load_context
from .graph_agent import LangGraphVideoAgent
from .llm import DeepSeekClient
from .report import render_report
from .queue_cli import add_commands, run_queue

DEFAULT_GOAL = "总结二分查找的前提、步骤、复杂度和常见错误"
LANGGRAPH_ENGINE = "langgraph"
LEGACY_ENGINE = "legacy"
LANGGRAPH_DEFAULT_DB = "outputs/langgraph_checkpoints.db"
LEGACY_DEFAULT_DB = "outputs/checkpoints.db"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="video-evidence-agent", description="Evidence-grounded long-video analysis Agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser("analyze", help="analyze a video transcript context")
    analyze.add_argument("--input", required=True, help="context JSON (title/duration_ms/segments)")
    analyze.add_argument("--goal", default=DEFAULT_GOAL)
    analyze.add_argument("--db", default=None, help=f"checkpoint sqlite path (default: {LANGGRAPH_DEFAULT_DB} for langgraph, {LEGACY_DEFAULT_DB} for legacy)")
    analyze.add_argument("--report", default="outputs/report.md")
    analyze.add_argument("--chunk-seconds", type=int, default=120)
    analyze.add_argument("--top-k", type=int, default=3)
    analyze.add_argument("--neighbor-radius", type=int, default=1)
    analyze.add_argument("--max-rounds", type=int, default=2)
    analyze.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"))
    analyze.add_argument(
        "--engine",
        choices=[LANGGRAPH_ENGINE, LEGACY_ENGINE],
        default=LANGGRAPH_ENGINE,
        help="langgraph: StateGraph with SqliteSaver, interrupt and resume (default); legacy: v0.1 linear loop",
    )

    review = subparsers.add_parser("review", help="resume a LangGraph run paused at a human review interrupt")
    review.add_argument("--db", default=LANGGRAPH_DEFAULT_DB)
    review.add_argument("--task-id", required=True)
    review.add_argument("--decision", choices=["accept", "reject"], required=True)
    review.add_argument("--note", default="")
    review.add_argument("--report", default="outputs/report.md")
    add_commands(subparsers, DEFAULT_GOAL)
    return parser


def _ensure_langgraph_db(db_path: str) -> None:
    """Refuse a DB file that holds the legacy checkpoints(task_id, status, payload) table."""
    path = Path(db_path)
    if not path.exists():
        return
    conn = sqlite3.connect(str(path))
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(checkpoints)").fetchall()}
    finally:
        conn.close()
    if columns and "task_id" in columns and "thread_id" not in columns:
        raise SystemExit(
            f"{db_path} uses the legacy checkpoint table schema; pass a separate --db such as {LANGGRAPH_DEFAULT_DB}"
        )


def _run_langgraph(args: argparse.Namespace, context) -> int:
    db_path = args.db or LANGGRAPH_DEFAULT_DB
    _ensure_langgraph_db(db_path)
    client = DeepSeekClient(model=args.model)
    agent = LangGraphVideoAgent(
        llm=client,
        db_path=db_path,
        chunk_ms=max(1, args.chunk_seconds) * 1000,
        top_k=args.top_k,
        neighbor_radius=args.neighbor_radius,
        max_rounds=args.max_rounds,
    )
    try:
        run = agent.run(context, args.goal)
        print(
            f"engine={LANGGRAPH_ENGINE} task_id={run.task_id} status={run.status} rounds={run.rounds} "
            f"from_checkpoint={run.from_checkpoint}"
        )
        print(
            f"claims={len(run.result.get('claims') or [])} llm_calls={getattr(client, 'calls', 0)} "
            f"total_tokens={getattr(client, 'total_tokens', 0)}"
        )
        if run.status == "pending_review":
            print("review_pending: 达到最大重试轮次仍未通过 Critic，等待人工复核")
            for error in run.critique.errors[:5]:
                print(f"warning: {error}")
            print(
                f'review: python -m video_agent review --db {db_path} --task-id {run.task_id} '
                f'--decision accept --note "人工确认保留警告" --report {args.report}'
            )
            return 0
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_report(run, context.title), encoding="utf-8")
        print(f"report={report_path}")
        if run.review is not None:
            print(f"review={run.review.get('decision')} note={run.review.get('note')}")
        if not run.critique.passed:
            for error in run.critique.errors[:5]:
                print(f"warning: {error}")
        return 0
    finally:
        agent.close()


def _run_legacy(args: argparse.Namespace, context) -> int:
    db_path = args.db or LEGACY_DEFAULT_DB
    store = CheckpointStore(db_path)
    client = DeepSeekClient(model=args.model)
    agent = VideoAgent(
        llm=client,
        store=store,
        chunk_ms=max(1, args.chunk_seconds) * 1000,
        top_k=args.top_k,
        neighbor_radius=args.neighbor_radius,
        max_rounds=args.max_rounds,
    )
    try:
        run = agent.run(context, args.goal)
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_report(run, context.title), encoding="utf-8")
    finally:
        store.close()

    print(f"engine={LEGACY_ENGINE} task_id={run.task_id} rounds={run.rounds} passed={run.critique.passed} from_checkpoint={run.from_checkpoint}")
    print(f"claims={len(run.result.get('claims') or [])} llm_calls={getattr(client, 'calls', 0)} total_tokens={getattr(client, 'total_tokens', 0)}")
    print(f"report={report_path}")
    if not run.critique.passed:
        for error in run.critique.errors[:5]:
            print(f"warning: {error}")
    return 0


def _run_review(args: argparse.Namespace) -> int:
    _ensure_langgraph_db(args.db)
    agent = LangGraphVideoAgent(llm=None, db_path=args.db)
    try:
        run = agent.resume(args.task_id, args.decision, args.note)
    finally:
        agent.close()
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(run, run.title), encoding="utf-8")
    decision = run.review.get("decision") if run.review else None
    print(f"engine={LANGGRAPH_ENGINE} task_id={run.task_id} status={run.status} rounds={run.rounds} review={decision}")
    print(f"report={report_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "review":
        return _run_review(args)
    if args.command != "analyze":
        return run_queue(args)
    context = load_context(args.input)
    if args.engine == LEGACY_ENGINE:
        return _run_legacy(args, context)
    return _run_langgraph(args, context)


if __name__ == "__main__":
    sys.exit(main())
