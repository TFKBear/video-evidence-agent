from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .agent import VideoAgent
from .checkpoint import CheckpointStore
from .context import load_context
from .llm import DeepSeekClient
from .report import render_report

DEFAULT_GOAL = "总结二分查找的前提、步骤、复杂度和常见错误"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="video-evidence-agent", description="Evidence-grounded long-video analysis Agent")
    subparsers = parser.add_subparsers(dest="command", required=True)
    analyze = subparsers.add_parser("analyze", help="analyze a video transcript context")
    analyze.add_argument("--input", required=True, help="context JSON (title/duration_ms/segments)")
    analyze.add_argument("--goal", default=DEFAULT_GOAL)
    analyze.add_argument("--db", default="outputs/checkpoints.db")
    analyze.add_argument("--report", default="outputs/report.md")
    analyze.add_argument("--chunk-seconds", type=int, default=120)
    analyze.add_argument("--top-k", type=int, default=3)
    analyze.add_argument("--neighbor-radius", type=int, default=1)
    analyze.add_argument("--max-rounds", type=int, default=2)
    analyze.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command != "analyze":
        return 2
    context = load_context(args.input)
    store = CheckpointStore(args.db)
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

    print(f"task_id={run.task_id} rounds={run.rounds} passed={run.critique.passed} from_checkpoint={run.from_checkpoint}")
    print(f"claims={len(run.result.get('claims') or [])} llm_calls={getattr(client, 'calls', 0)} total_tokens={getattr(client, 'total_tokens', 0)}")
    print(f"report={report_path}")
    if not run.critique.passed:
        for error in run.critique.errors[:5]:
            print(f"warning: {error}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
