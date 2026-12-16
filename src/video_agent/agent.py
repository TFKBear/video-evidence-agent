from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from .checkpoint import CheckpointStore
from .chunking import build_chunks
from .evidence import Critique, critique_result
from .models import Segment, VideoContext
from .prompts import SYSTEM_PROMPT, context_block, executor_prompt, planner_prompt
from .retrieval import RetrievalResult, retrieve, segments_in_chunks


@dataclass(frozen=True)
class AgentRun:
    task_id: str
    goal: str
    plan: dict[str, Any]
    result: dict[str, Any]
    critique: Critique
    rounds: int
    from_checkpoint: bool
    retrieval: RetrievalResult
    context_segments: tuple[Segment, ...]


class VideoAgent:
    """Planner -> Executor -> deterministic Critic loop with retrieval, neighbor expansion and checkpoints."""

    def __init__(
        self,
        llm: Any,
        store: CheckpointStore | None = None,
        chunk_ms: int = 300_000,
        top_k: int = 3,
        neighbor_radius: int = 1,
        max_rounds: int = 2,
    ) -> None:
        if max_rounds < 1:
            raise ValueError("max_rounds must be >= 1")
        if chunk_ms <= 0:
            raise ValueError("chunk_ms must be positive")
        self.llm = llm
        self.store = store
        self.chunk_ms = chunk_ms
        self.top_k = top_k
        self.neighbor_radius = neighbor_radius
        self.max_rounds = max_rounds

    def task_id(self, context: VideoContext, goal: str) -> str:
        payload = {
            "title": context.title,
            "duration_ms": context.duration_ms,
            "segments": [
                {"id": s.id, "start_ms": s.start_ms, "end_ms": s.end_ms, "asr": s.asr, "ocr": list(s.ocr)}
                for s in context.segments
            ],
            "goal": goal,
            "chunk_ms": self.chunk_ms,
            "top_k": self.top_k,
            "neighbor_radius": self.neighbor_radius,
            "max_rounds": self.max_rounds,
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def run(self, context: VideoContext, goal: str) -> AgentRun:
        goal = goal.strip()
        if not goal:
            raise ValueError("goal must not be empty")
        chunks = build_chunks(context.segments, self.chunk_ms)
        retrieval = retrieve(goal, chunks, top_k=self.top_k, neighbor_radius=self.neighbor_radius)
        context_segments = tuple(segments_in_chunks(context.segments, retrieval.context_chunks))
        task_id = self.task_id(context, goal)

        if self.store is not None:
            cached = self.store.get(task_id)
            if cached and cached["status"] == "completed":
                payload = cached["payload"]
                critique_data = payload.get("critique") or {}
                critique = Critique(
                    passed=bool(critique_data.get("passed")),
                    errors=tuple(critique_data.get("errors") or ()),
                    checked_claims=int(critique_data.get("checked_claims") or 0),
                )
                return AgentRun(
                    task_id=task_id,
                    goal=goal,
                    plan=payload.get("plan") or {},
                    result=payload.get("result") or {},
                    critique=critique,
                    rounds=int(payload.get("rounds") or 0),
                    from_checkpoint=True,
                    retrieval=retrieval,
                    context_segments=context_segments,
                )

        context_text = context_block(list(context_segments))
        plan = self.llm.chat_json(SYSTEM_PROMPT, planner_prompt(goal, context_text))
        if not isinstance(plan, dict) or not isinstance(plan.get("tasks"), list) or not plan["tasks"]:
            plan = {"tasks": [{"id": "t1", "question": goal}]}
        plan["tasks"] = plan["tasks"][:3]

        segment_map = {segment.id: segment for segment in context_segments}
        feedback: list[str] = []
        result: dict[str, Any] = {}
        critique = Critique(False, ("executor has not run",), 0)
        used_rounds = 0
        for round_index in range(1, self.max_rounds + 1):
            used_rounds = round_index
            result = self.llm.chat_json(
                SYSTEM_PROMPT, executor_prompt(goal, plan, context_text, feedback or None)
            )
            critique = critique_result(result, segment_map)
            if self.store is not None:
                self.store.save(
                    task_id,
                    "in_progress",
                    {
                        "plan": plan,
                        "result": result if isinstance(result, dict) else {"raw": result},
                        "critique": critique.to_dict(),
                        "rounds": used_rounds,
                    },
                )
            if critique.passed or round_index == self.max_rounds:
                break
            feedback = list(critique.errors)

        if self.store is not None:
            self.store.save(
                task_id,
                "completed",
                {
                    "plan": plan,
                    "result": result if isinstance(result, dict) else {"raw": result},
                    "critique": critique.to_dict(),
                    "rounds": used_rounds,
                },
            )
        return AgentRun(
            task_id=task_id,
            goal=goal,
            plan=plan,
            result=result if isinstance(result, dict) else {"raw": result},
            critique=critique,
            rounds=used_rounds,
            from_checkpoint=False,
            retrieval=retrieval,
            context_segments=context_segments,
        )
