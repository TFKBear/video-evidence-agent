import os

import pytest

from video_agent.agent import VideoAgent
from video_agent.checkpoint import CheckpointStore
from video_agent.context import load_context
from video_agent.llm import DeepSeekClient


@pytest.mark.skipif(not os.environ.get("DEEPSEEK_API_KEY"), reason="DEEPSEEK_API_KEY is not set")
def test_real_deepseek_planner_executor_critic_flow(tmp_path):
    context = load_context("data/demo_binary_search.json")
    client = DeepSeekClient(timeout_seconds=120)
    store = CheckpointStore(tmp_path / "checkpoints.db")
    agent = VideoAgent(
        llm=client,
        store=store,
        chunk_ms=120_000,
        top_k=3,
        neighbor_radius=1,
        max_rounds=2,
    )

    run = agent.run(context, "总结二分查找的前提、步骤、复杂度和常见错误")

    assert run.critique.passed, run.critique.errors
    assert isinstance(run.result.get("summary"), str) and run.result["summary"].strip()
    assert len(run.result.get("claims") or []) >= 2
    assert client.calls >= 2
    assert client.total_tokens > 0
    assert run.retrieval.top_chunk_ids
