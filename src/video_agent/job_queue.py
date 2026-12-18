"""Single-host, multi-process queue for the SQLite-backed graph.

A Redis sorted set schedules both ready jobs and redelivery. Each transition
updates the job hash and its due time in one MULTI/EXEC. All writers take
the same OS file lock, also fencing SQLite and report writes. A busy worker
cannot lose its job to a timeout; a dead worker releases its lock on exit.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable
from uuid import uuid4

from filelock import FileLock, Timeout
from redis import Redis
from redis.exceptions import RedisError

from .graph_agent import LangGraphVideoAgent, TERMINAL_STATUSES
from .llm import DeepSeekClient, TransientLLMError
from .models import VideoContext
from .report import render_report

DEFAULT_URL = "redis://127.0.0.1:16389/0"
DEFAULT_DIR = "outputs/queue"
JOB_ID = re.compile(r"[0-9a-f]{64}")


def _digest(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _write(path: Path, text: str) -> None:
    temp = path.with_suffix("." + uuid4().hex + ".tmp")
    try:
        temp.write_bytes(text.encode("utf-8"))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class JobQueue:
    def __init__(
        self, redis: Redis, root: Path, *, recovery_seconds: float = 10,
        retry_seconds: float = 2, client_factory: Callable = DeepSeekClient,
    ):
        self.redis = redis  # decode_responses=True
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.prefix = "vea:v1:" + _digest(os.path.normcase(str(self.root)))[:24] + ":"
        self.due = self.prefix + "due"
        self.recovery_seconds = recovery_seconds
        self.retry_seconds = retry_seconds
        self.client_factory = client_factory

    def _dir(self, job: str) -> Path:
        if not JOB_ID.fullmatch(job):
            raise ValueError("invalid queue job id")
        return self.root / job

    def _lock(self, job: str, timeout: float = 0) -> FileLock:
        return FileLock(str(self._dir(job) / "job.lock"), timeout=timeout)

    def _transition(self, job: str, state: str, *, delay: float | None = None, **fields) -> None:
        """Caller holds job.lock. Terminal and review states have no due entry."""
        now = time.time()
        with self.redis.pipeline(transaction=True) as tx:
            tx.hset(self.prefix + job, mapping={"status": state, "updated": now, **fields})
            if delay is None:
                tx.zrem(self.due, job)
            else:
                tx.zadd(self.due, {job: now + delay})
            tx.execute()

    def status(self, job: str) -> dict:
        folder = self._dir(job)
        info = self.redis.hgetall(self.prefix + job)
        if not info:
            raise KeyError("unknown job id")
        for key in ("attempts", "max_attempts", "rounds"):
            if key in info:
                info[key] = int(info[key])
        info["job_id"] = job
        if info["status"] in TERMINAL_STATUSES:
            info["report"] = str(folder / "report.md")
        elif info["status"] == "pending_review":
            info["draft"] = str(folder / "review.md")
        return info

    def submit(
        self, context: VideoContext, goal: str, *, model: str = "deepseek-chat",
        chunk_seconds: int = 120, top_k: int = 3, neighbor_radius: int = 1,
        max_rounds: int = 2, max_attempts: int = 3,
    ) -> dict:
        if not goal.strip() or not model.strip():
            raise ValueError("empty goal or model")
        if min(chunk_seconds, top_k, max_rounds, max_attempts) < 1 or neighbor_radius < 0:
            raise ValueError("invalid graph or retry settings")
        spec = {
            "context": asdict(context), "goal": goal.strip(), "model": model.strip(),
            "graph": {"chunk_ms": chunk_seconds * 1000, "top_k": top_k,
                      "neighbor_radius": neighbor_radius, "max_rounds": max_rounds},
        }
        # The transport retry budget is not part of the analysis identity.
        raw = json.dumps(spec, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        job = _digest(raw)
        folder = self._dir(job)
        folder.mkdir(exist_ok=True)
        if self.redis.exists(self.prefix + job):
            return dict(self.status(job), duplicate=True)
        with self._lock(job, timeout=5):
            if self.redis.exists(self.prefix + job):
                return dict(self.status(job), duplicate=True)
            _write(folder / "request.json", raw)
            self._transition(job, "queued", delay=0, attempts=0, max_attempts=max_attempts,
                             created=time.time(), error="")
            return dict(self.status(job), duplicate=False)

    def retry(self, job: str) -> dict:
        with self._lock(job):
            if self.status(job)["status"] != "failed":
                raise ValueError("only failed jobs can be retried")
            self._transition(job, "queued", delay=0, attempts=0, error="")
            return self.status(job)

    def _publish(self, job, run) -> None:
        name = "review.md" if run.status == "pending_review" else "report.md"
        _write(self._dir(job) / name, render_report(run, run.title))
        self._transition(job, run.status, thread_id=run.task_id, rounds=run.rounds, error="")

    def decide(self, job: str, decision: str, note: str = "") -> dict:
        if decision not in ("accept", "reject"):
            raise ValueError("expected accept or reject")
        with self._lock(job):
            info = self.status(job)
            if info["status"] != "pending_review":
                raise ValueError("job is not waiting for review")
            with LangGraphVideoAgent(None, self._dir(job) / "state.db") as agent:
                # SQLite may have committed before the report or Redis update failed.
                # Republish that first decision, never replace it on redelivery.
                result = agent.committed_review(info["thread_id"])
                if result is None:
                    result = agent.resume(info["thread_id"], decision, note)
                elif result.review["decision"] != decision:
                    self._publish(job, result)
                    raise ValueError("a different decision was already committed; check status")
            self._publish(job, result)
            return self.status(job)

    def _execute(self, job: str):
        folder = self._dir(job)
        raw = (folder / "request.json").read_text(encoding="utf-8")
        if _digest(raw) != job:
            raise ValueError("invalid request checksum")
        spec = json.loads(raw)
        context = VideoContext.from_dict(spec["context"])
        # Let the queue handle transient failures, not two nested retry loops.
        client = self.client_factory(model=spec["model"], max_attempts=1)
        try:
            with LangGraphVideoAgent(client, folder / "state.db", **spec["graph"]) as agent:
                return agent.run(context, spec["goal"])
        finally:
            client.session.close()

    def _process(self, job: str) -> dict | None:
        # The candidate list may have changed while this process waited.
        score = self.redis.zscore(self.due, job)
        if score is None or score > time.time():
            return None
        info = self.status(job)
        attempt = info["attempts"] + 1
        if attempt > info["max_attempts"]:
            self._transition(job, "failed", error="WorkerInterrupted")
            return self.status(job)

        self._transition(job, "running", delay=self.recovery_seconds, attempts=attempt, error="")
        try:
            result = self._execute(job)
            self._publish(job, result)
        except TransientLLMError as exc:
            if attempt < info["max_attempts"]:
                self._transition(job, "retrying", delay=self.retry_seconds * 2 ** min(attempt - 1, 5),
                                 error=type(exc).__name__)
            else:
                self._transition(job, "failed", error=type(exc).__name__)
        except RedisError:
            # Redis may already have committed the transaction. Leave the due
            # index intact on disconnect, instead of overwriting a valid result.
            raise
        except Exception as exc:
            # Never persist provider response bodies, prompts or secrets in Redis.
            self._transition(job, "failed", error=type(exc).__name__)
        return self.status(job)

    def work_once(self) -> dict | None:
        for job in self.redis.zrangebyscore(self.due, "-inf", time.time()):
            try:
                with self._lock(job):
                    result = self._process(job)
                    if result:
                        return result
            except Timeout:
                continue  # the original worker is still running
        return None
