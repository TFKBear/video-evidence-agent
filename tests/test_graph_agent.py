import sqlite3

import pytest

from video_agent.graph_agent import LangGraphVideoAgent
from video_agent.models import Segment, VideoContext


class ScriptedLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.prompts = []

    def chat_json(self, system_prompt, user_prompt, temperature=0.2):
        self.calls += 1
        self.prompts.append(user_prompt)
        if not self.responses:
            raise AssertionError("unexpected LLM call")
        return self.responses.pop(0)


PLAN = {"tasks": [{"id": "t1", "question": "总结二分查找的前提与复杂度"}]}
VALID = {
    "summary": "二分查找要求数组有序，时间复杂度为 O(log n)。",
    "claims": [
        {
            "text": "二分查找的前提是数组有序",
            "evidence": [{"segment_id": "s1", "source": "ASR", "quote": "二分查找的前提是数组有序"}],
        }
    ],
    "suggestions": ["用有序数组练习"],
}
INVALID = {
    "summary": "编造的结果",
    "claims": [
        {
            "text": "二分查找不需要数组有序",
            "evidence": [{"segment_id": "s1", "source": "ASR", "quote": "二分查找不需要数组有序"}],
        }
    ],
}


def _context():
    return VideoContext(
        title="二分查找小课",
        duration_ms=400_000,
        segments=(
            Segment("s1", 120_000, 180_000, "二分查找的前提是数组有序，算法每次看中间元素。"),
            Segment("s2", 190_000, 230_000, "二分查找的时间复杂度为 O(log n)。"),
            Segment("s3", 300_000, 330_000, "今天的课程到此结束。"),
        ),
    )


def _agent(tmp_path, llm, max_rounds=2, name="graph.db"):
    return LangGraphVideoAgent(
        llm=llm,
        db_path=tmp_path / name,
        chunk_ms=120_000,
        top_k=1,
        neighbor_radius=1,
        max_rounds=max_rounds,
    )


def test_langgraph_pass_first_round_marks_completed(tmp_path):
    llm = ScriptedLLM([PLAN, VALID])
    with _agent(tmp_path, llm) as agent:
        run = agent.run(_context(), "总结二分查找")

    assert run.status == "completed"
    assert run.critique.passed is True
    assert run.rounds == 1
    assert run.review is None
    assert run.from_checkpoint is False
    assert llm.calls == 2
    assert run.retrieval.top_chunk_ids
    assert [segment.id for segment in run.context_segments]

    conn = sqlite3.connect(tmp_path / "graph.db")
    try:
        assert conn.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]
    finally:
        conn.close()


def test_langgraph_failed_critique_routes_feedback_and_retries(tmp_path):
    llm = ScriptedLLM([PLAN, INVALID, VALID])
    with _agent(tmp_path, llm) as agent:
        run = agent.run(_context(), "总结二分查找")

    assert run.status == "completed"
    assert run.critique.passed is True
    assert run.rounds == 2
    assert llm.calls == 3
    assert "上一轮结果未通过校验" in llm.prompts[2]
    assert "quote not found verbatim" in llm.prompts[2]


def test_langgraph_exhausted_rounds_interrupts_for_human_review(tmp_path):
    llm = ScriptedLLM([PLAN, INVALID, INVALID])
    with _agent(tmp_path, llm) as agent:
        run = agent.run(_context(), "总结二分查找")

        assert run.status == "pending_review"
        assert run.critique.passed is False
        assert run.rounds == 2
        assert llm.calls == 3
        assert run.review is None
        assert run.review_payload is not None
        assert run.review_payload["attempt"] == 2
        assert any("quote not found verbatim" in item for item in run.review_payload["errors"])

        resumed = agent.resume(run.task_id, "accept", "人工确认，保留警告")
        assert resumed.status == "accepted_with_warnings"
        assert resumed.review == {"decision": "accept", "accepted": True, "note": "人工确认，保留警告"}
        assert resumed.critique.passed is False
        assert resumed.rounds == 2
        assert resumed.from_checkpoint is True
        assert llm.calls == 3


def test_langgraph_pending_review_survives_restart_and_can_be_rejected(tmp_path):
    first_llm = ScriptedLLM([PLAN, INVALID, INVALID])
    with _agent(tmp_path, first_llm, name="shared.db") as agent:
        run = agent.run(_context(), "总结二分查找")
        assert run.status == "pending_review"
        task_id = run.task_id

    second_llm = ScriptedLLM([])
    with _agent(tmp_path, second_llm, name="shared.db") as restarted:
        resumed = restarted.resume(task_id, "reject", "证据不足，退回")

    assert resumed.status == "rejected"
    assert resumed.review == {"decision": "reject", "accepted": False, "note": "证据不足，退回"}
    assert resumed.critique.passed is False
    assert resumed.rounds == 2
    assert second_llm.calls == 0


def test_langgraph_completed_checkpoint_is_reused_without_llm(tmp_path):
    first_llm = ScriptedLLM([PLAN, VALID])
    with _agent(tmp_path, first_llm, name="reuse.db") as agent:
        first = agent.run(_context(), "总结二分查找")

    second_llm = ScriptedLLM([])
    with _agent(tmp_path, second_llm, name="reuse.db") as restarted:
        second = restarted.run(_context(), "总结二分查找")

    assert second.from_checkpoint is True
    assert second.status == "completed"
    assert second.task_id == first.task_id
    assert second.result == first.result
    assert second_llm.calls == 0


def test_langgraph_rejects_empty_goal_and_unknown_thread_resume(tmp_path):
    llm = ScriptedLLM([])
    with _agent(tmp_path, llm) as agent:
        with pytest.raises(ValueError):
            agent.run(_context(), "   ")
        with pytest.raises(ValueError):
            agent.resume("0000000000000000", "accept")
    assert llm.calls == 0


def test_langgraph_resume_rejects_unknown_decision(tmp_path):
    llm = ScriptedLLM([PLAN, INVALID, INVALID])
    with _agent(tmp_path, llm) as agent:
        run = agent.run(_context(), "总结二分查找")
        assert run.status == "pending_review"
        with pytest.raises(ValueError):
            agent.resume(run.task_id, "maybe")
        snapshot_pending = agent._graph.get_state(agent._config(run.task_id))
        assert snapshot_pending.interrupts
