"""Opt-in real Redis tests. Only use a fresh temporary namespace."""
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from video_agent.context import load_context
from video_agent.llm import PermanentLLMError, TransientLLMError


@pytest.fixture
def queue(tmp_path):
    url = os.getenv("VIDEO_AGENT_TEST_REDIS")
    if not url:
        pytest.skip("set VIDEO_AGENT_TEST_REDIS to a local Redis test database")
    from redis import Redis
    from video_agent.job_queue import JobQueue

    with Redis.from_url(url, decode_responses=True) as db:
        q = JobQueue(db, tmp_path, recovery_seconds=0, retry_seconds=0)
        try:
            yield q
        finally:
            keys = list(db.scan_iter(match=q.prefix + "*"))
            if keys:
                db.delete(*keys)


@pytest.fixture
def video():
    return load_context("data/demo_binary_search.json")


def client(*replies):
    llm = Mock()
    llm.chat_json.side_effect = replies
    return llm


PLAN = {"tasks": [{"question": "test"}]}
EMPTY = {"claims": []}


def test_concurrent_submit_same_input_and_different_options(queue, video):
    with ThreadPoolExecutor(max_workers=8) as pool:
        all_jobs = list(pool.map(lambda _: queue.submit(video, " same "), range(12)))
    assert sum(not r["duplicate"] for r in all_jobs) == 1
    assert len({r["job_id"] for r in all_jobs}) == 1
    assert queue.submit(video, "same")["duplicate"]
    assert not queue.submit(video, "same", model="other")["duplicate"]
    assert not queue.submit(video, "same", top_k=8)["duplicate"]
    assert queue.redis.zcard(queue.due) == 3
    assert video.title not in str(queue.redis.hgetall(queue.prefix + all_jobs[0]["job_id"]))


def test_busy_worker_is_fenced_even_after_delivery_due(queue, video):
    entered = threading.Event()
    proceed = threading.Event()

    def block(*args):
        entered.set()
        assert proceed.wait(10)
        raise PermanentLLMError("do not expose raw upstream data")

    qid = queue.submit(video, "test")["job_id"]
    api = client()
    api.chat_json.side_effect = block
    queue.client_factory = lambda **kw: api
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(queue.work_once)
        try:
            assert entered.wait(10)
            assert queue.status(qid)["status"] == "running"
            assert queue.submit(video, "test")["duplicate"]
            assert queue.work_once() is None
        finally:
            proceed.set()
        failed = future.result()
    assert failed["error"] == "PermanentLLMError"
    assert failed["status"] == "failed" and failed["attempts"] == 1
    assert "upstream" not in str(failed)
    assert queue.work_once() is None


def test_retry_after_executor_failure_does_not_replan(queue, video):
    api = client(PLAN, TransientLLMError("503"), EMPTY)
    queue.client_factory = lambda **kw: api
    job = queue.submit(video, "test", max_rounds=1)["job_id"]
    assert queue.work_once()["status"] == "retrying"
    pending = queue.work_once()
    assert pending["attempts"] == 2 and pending["status"] == "pending_review"
    assert api.chat_json.call_count == 3
    assert queue.work_once() is None
    assert queue.submit(video, "test", max_rounds=1)["duplicate"]
    assert queue.decide(job, "accept")["status"] == "accepted_with_warnings"
    with pytest.raises(ValueError):
        queue.decide(job, "reject")
    assert api.chat_json.call_count == 3


def test_bounded_retry_and_manual_requeue(queue, video):
    api = client(TransientLLMError("busy"), TransientLLMError("busy"), PLAN, EMPTY)
    queue.client_factory = lambda **kw: api
    job = queue.submit(video, "test", max_attempts=2, max_rounds=1)["job_id"]
    assert queue.work_once()["status"] == "retrying"
    assert queue.work_once()["status"] == "failed"
    assert queue.work_once() is None
    assert queue.retry(job)["status"] == "queued"
    assert queue.work_once()["status"] == "pending_review"


@pytest.mark.parametrize("repeat", ["accept", "reject"])
def test_review_publication_recovers_after_interruption(queue, video, monkeypatch, repeat):
    api = client(PLAN, EMPTY)
    queue.client_factory = lambda **kw: api
    job = queue.submit(video, "test", max_rounds=1)["job_id"]
    assert queue.work_once()["status"] == "pending_review"
    with monkeypatch.context() as m:
        m.setattr(queue, "_publish", Mock(side_effect=OSError("interrupted")))
        with pytest.raises(OSError):
            queue.decide(job, "reject")
    # A failed status write must not allow overwriting the committed decision.
    if repeat == "accept":
        with pytest.raises(ValueError, match="already committed"):
            queue.decide(job, repeat)
    else:
        queue.decide(job, repeat)
    assert queue.status(job)["status"] == "rejected"
    assert api.chat_json.call_count == 2


def test_input_and_id_validation(queue, video):
    with pytest.raises(ValueError):
        queue.submit(video, "  ")
    with pytest.raises(ValueError):
        queue.submit(video, "test", max_attempts=0)
    with pytest.raises(ValueError):
        queue.status("../bad")
    with pytest.raises(KeyError):
        queue.status("0" * 64)


def test_damaged_request_is_not_executed(queue, video):
    api = Mock()
    queue.client_factory = api
    job = queue.submit(video, "test")["job_id"]
    (queue.root / job / "request.json").write_text("{}", encoding="utf-8")
    assert queue.work_once()["status"] == "failed"
    api.assert_not_called()


def test_http_timeout_waits_for_backoff_before_redelivery(queue, video, monkeypatch):
    import requests
    from video_agent.llm import DeepSeekClient

    client_with_timeout = DeepSeekClient(api_key="offline", max_attempts=1)
    post = Mock(side_effect=requests.Timeout("local test only"))
    monkeypatch.setattr(client_with_timeout.session, "post", post)
    queue.client_factory = lambda **kw: client_with_timeout
    queue.retry_seconds = 30
    job = queue.submit(video, "timeout", max_attempts=3)["job_id"]
    assert queue.work_once()["status"] == "retrying"
    assert queue.work_once() is None
    score = queue.redis.zscore(queue.due, job)
    assert round(score - float(queue.status(job)["updated"])) == 30
    assert post.call_count == 1
