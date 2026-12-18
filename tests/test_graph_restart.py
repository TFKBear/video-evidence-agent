"""Regression: interrupted graph and pending-review runs must not replay the planner."""
import pytest

from video_agent.context import load_context
from video_agent.graph_agent import LangGraphVideoAgent
from video_agent.llm import TransientLLMError


class Replies:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = 0

    def chat_json(self, *args):
        self.calls += 1
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def test_restart_after_executor_error_and_pending_interrupt(tmp_path):
    context = load_context("data/demo_binary_search.json")
    db = tmp_path / "checkpoint.sqlite"
    first = Replies({"tasks": [{"question": "test"}]}, TransientLLMError("503"))
    with LangGraphVideoAgent(first, db, max_rounds=1) as agent:
        with pytest.raises(TransientLLMError):
            agent.run(context, "test")
    # One executor call, no re-planning. An invalid answer must stay pending.
    second = Replies({"claims": []})
    with LangGraphVideoAgent(second, db, max_rounds=1) as agent:
        pending = agent.run(context, "test")
        assert pending.status == "pending_review"
        assert agent.run(context, "test").status == "pending_review"
        assert second.calls == 1
        assert agent.resume(pending.task_id, "reject").status == "rejected"
