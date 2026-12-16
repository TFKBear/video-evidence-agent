import pytest

from video_agent.agent import VideoAgent
from video_agent.checkpoint import CheckpointStore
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


def test_invalid_first_round_is_retried_with_feedback_and_passes(tmp_path):
    store = CheckpointStore(tmp_path / "cp.db")
    llm = ScriptedLLM([PLAN, INVALID, VALID])
    agent = VideoAgent(llm=llm, store=store, chunk_ms=120_000, top_k=1, neighbor_radius=1, max_rounds=2)

    run = agent.run(_context(), "总结二分查找")

    assert run.critique.passed is True
    assert run.rounds == 2
    assert llm.calls == 3  # planner + two executor rounds
    assert "上一轮结果未通过校验" in llm.prompts[2]
    assert "quote not found verbatim" in llm.prompts[2]
    saved = store.get(run.task_id)
    assert saved is not None and saved["status"] == "completed"
    assert save_ok(store, run.task_id)


def save_ok(store, task_id):
    return store.get(task_id)["payload"]["critique"]["passed"] is True


def test_max_rounds_keeps_warning_and_does_not_loop_forever(tmp_path):
    store = CheckpointStore(tmp_path / "cp.db")
    llm = ScriptedLLM([PLAN, INVALID, INVALID])
    agent = VideoAgent(llm=llm, store=store, chunk_ms=120_000, top_k=1, neighbor_radius=1, max_rounds=2)

    run = agent.run(_context(), "总结二分查找")

    assert run.critique.passed is False
    assert run.rounds == 2
    assert llm.calls == 3
    assert any("quote not found verbatim" in error for error in run.critique.errors)
    assert store.get(run.task_id)["payload"]["critique"]["passed"] is False


def test_completed_checkpoint_is_reused_without_calling_llm_again(tmp_path):
    db = tmp_path / "cp.db"
    first_llm = ScriptedLLM([PLAN, VALID])
    first_agent = VideoAgent(
        llm=first_llm, store=CheckpointStore(db), chunk_ms=120_000, top_k=1, neighbor_radius=1, max_rounds=2
    )
    first = first_agent.run(_context(), "总结二分查找")
    assert first.from_checkpoint is False and first_llm.calls == 2

    second_llm = ScriptedLLM([])
    second_agent = VideoAgent(
        llm=second_llm, store=CheckpointStore(db), chunk_ms=120_000, top_k=1, neighbor_radius=1, max_rounds=2
    )
    second = second_agent.run(_context(), "总结二分查找")

    assert second.from_checkpoint is True
    assert second.task_id == first.task_id
    assert second.critique.passed is True
    assert second.result == first.result
    assert second_llm.calls == 0


def test_empty_goal_is_rejected(tmp_path):
    agent = VideoAgent(llm=ScriptedLLM([]), store=CheckpointStore(tmp_path / "cp.db"), max_rounds=1)
    with pytest.raises(ValueError):
        agent.run(_context(), "   ")
