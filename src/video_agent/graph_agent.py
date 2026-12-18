from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .chunking import build_chunks
from .evidence import Critique, critique_result
from .models import Chunk, Segment, VideoContext
from .prompts import SYSTEM_PROMPT, context_block, executor_prompt, planner_prompt
from .retrieval import RetrievalResult, retrieve, segments_in_chunks

TERMINAL_STATUSES = {"completed", "accepted_with_warnings", "rejected"}
ACCEPT_DECISIONS = {"accept", "accepted", "approve", "approved", "continue", "yes"}
MAX_PLAN_TASKS = 3


class AgentState(TypedDict, total=False):
    """Unified task state carried by every LangGraph node and persisted by SqliteSaver."""

    title: str
    goal: str
    task_id: str
    plan: dict[str, Any]
    context_text: str
    context_segments: list[dict[str, Any]]
    scores: dict[str, float]
    top_chunk_ids: list[str]
    context_chunk_ids: list[str]
    feedback: list[str]
    attempt: int
    max_rounds: int
    result: dict[str, Any]
    critique: dict[str, Any]
    status: str
    review: dict[str, Any] | None


@dataclass(frozen=True)
class GraphRun:
    """Result of one LangGraph workflow run, shaped to reuse the legacy Markdown renderer."""

    task_id: str
    title: str
    goal: str
    plan: dict[str, Any]
    result: dict[str, Any]
    critique: Critique
    rounds: int
    from_checkpoint: bool
    status: str
    review: dict[str, Any] | None
    review_payload: dict[str, Any] | None
    retrieval: RetrievalResult
    context_segments: tuple[Segment, ...]


def build_video_graph(llm: Any, max_rounds: int) -> StateGraph:
    """Build the planner to executor to critic StateGraph with conditional routing."""

    if max_rounds < 1:
        raise ValueError("max_rounds must be >= 1")

    def plan_node(state: AgentState) -> dict[str, Any]:
        plan = llm.chat_json(SYSTEM_PROMPT, planner_prompt(state["goal"], state["context_text"]))
        if not isinstance(plan, dict) or not isinstance(plan.get("tasks"), list) or not plan["tasks"]:
            plan = {"tasks": [{"id": "t1", "question": state["goal"]}]}
        plan["tasks"] = plan["tasks"][:MAX_PLAN_TASKS]
        return {"plan": plan, "status": "planned"}

    def execute_node(state: AgentState) -> dict[str, Any]:
        feedback = list(state.get("feedback") or [])
        result = llm.chat_json(
            SYSTEM_PROMPT,
            executor_prompt(state["goal"], state.get("plan") or {}, state["context_text"], feedback or None),
        )
        if not isinstance(result, dict):
            result = {"raw": result}
        return {"result": result, "attempt": int(state.get("attempt") or 0) + 1, "status": "reviewing"}

    def critic_node(state: AgentState) -> dict[str, Any]:
        segment_map = {
            item["id"]: Segment(
                id=item["id"],
                start_ms=int(item["start_ms"]),
                end_ms=int(item["end_ms"]),
                asr=item.get("asr") or "",
                ocr=tuple(item.get("ocr") or ()),
            )
            for item in (state.get("context_segments") or [])
        }
        critique = critique_result(state.get("result"), segment_map)
        passed = critique.passed
        return {
            "critique": critique.to_dict(),
            "feedback": [] if passed else list(critique.errors),
            "status": "completed" if passed else "retrying",
        }

    def route_after_critic(state: AgentState) -> str:
        critique = state.get("critique") or {}
        if critique.get("passed"):
            return "end"
        if int(state.get("attempt") or 0) == max_rounds:
            return "human_review"
        return "execute"

    def human_review_node(state: AgentState) -> dict[str, Any]:
        critique = state.get("critique") or {}
        result = state.get("result") or {}
        payload = {
            "task_id": state.get("task_id") or "",
            "goal": state.get("goal") or "",
            "attempt": int(state.get("attempt") or 0),
            "max_rounds": int(state.get("max_rounds") or max_rounds),
            "errors": list(critique.get("errors") or []),
            "summary": str(result.get("summary") or ""),
            "claims": len(result.get("claims") or []),
            "instruction": "resume with {'decision': 'accept' | 'reject', 'note': '...'}",
        }
        decision = interrupt(payload)
        if isinstance(decision, dict):
            verdict = str(decision.get("decision") or "").strip().lower()
            note = str(decision.get("note") or "")
        else:
            verdict = str(decision or "").strip().lower()
            note = ""
        accepted = verdict in ACCEPT_DECISIONS
        return {
            "review": {"decision": verdict, "accepted": accepted, "note": note},
            "status": "accepted_with_warnings" if accepted else "rejected",
        }

    builder = StateGraph(AgentState)
    builder.add_node("plan", plan_node)
    builder.add_node("execute", execute_node)
    builder.add_node("critic", critic_node)
    builder.add_node("human_review", human_review_node)
    builder.add_edge(START, "plan")
    builder.add_edge("plan", "execute")
    builder.add_edge("execute", "critic")
    builder.add_conditional_edges(
        "critic",
        route_after_critic,
        {"execute": "execute", "human_review": "human_review", "end": END},
    )
    builder.add_edge("human_review", END)
    return builder


class LangGraphVideoAgent:
    """StateGraph implementation: Planner, Executor, deterministic Critic, retry loop and human review interrupt.

    The graph is compiled with LangGraph's SqliteSaver keyed by thread_id (task_id), so every node update is
    persisted and a pending human review survives a process restart and can be resumed with Command(resume=...).
    """

    def __init__(
        self,
        llm: Any,
        db_path: str | Path = "outputs/langgraph_checkpoints.db",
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
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.chunk_ms = chunk_ms
        self.top_k = top_k
        self.neighbor_radius = neighbor_radius
        self.max_rounds = max_rounds
        self._connection = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._saver = SqliteSaver(self._connection)
        self._saver.setup()
        self._graph = build_video_graph(llm, max_rounds).compile(checkpointer=self._saver)

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "LangGraphVideoAgent":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def task_id(self, context: VideoContext, goal: str) -> str:
        payload = {
            "engine": "langgraph-v1",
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

    @staticmethod
    def _config(task_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": task_id}}

    def _initial_state(
        self,
        context: VideoContext,
        goal: str,
        task_id: str,
        retrieval: RetrievalResult,
        context_segments: tuple[Segment, ...],
    ) -> dict[str, Any]:
        return {
            "title": context.title,
            "goal": goal,
            "task_id": task_id,
            "plan": {},
            "context_text": context_block(list(context_segments)),
            "context_segments": [_segment_to_state(s) for s in context_segments],
            "scores": dict(retrieval.scores),
            "top_chunk_ids": list(retrieval.top_chunk_ids),
            "context_chunk_ids": [chunk.id for chunk in retrieval.context_chunks],
            "feedback": [],
            "attempt": 0,
            "max_rounds": self.max_rounds,
            "result": {},
            "critique": {},
            "status": "new",
            "review": None,
        }

    def _snapshot_to_run(
        self,
        snapshot: Any,
        *,
        from_checkpoint: bool,
        task_id: str,
    ) -> GraphRun:
        values = dict(snapshot.values or {})
        critique_data = values.get("critique") or {}
        critique = Critique(
            passed=bool(critique_data.get("passed")),
            errors=tuple(critique_data.get("errors") or ()),
            checked_claims=int(critique_data.get("checked_claims") or 0),
        )
        top_ids = tuple(values.get("top_chunk_ids") or ())
        context_chunk_ids = tuple(values.get("context_chunk_ids") or ())
        context_chunks = tuple(
            Chunk(id=chunk_id, start_ms=0, end_ms=0, segment_ids=(), text="") for chunk_id in context_chunk_ids
        )
        retrieval = RetrievalResult(
            query=str(values.get("goal") or ""),
            scores={str(k): float(v) for k, v in (values.get("scores") or {}).items()},
            top_chunk_ids=top_ids,
            context_chunks=context_chunks,
        )
        context_segments = tuple(
            Segment(
                id=item["id"],
                start_ms=int(item["start_ms"]),
                end_ms=int(item["end_ms"]),
                asr=item.get("asr") or "",
                ocr=tuple(item.get("ocr") or ()),
            )
            for item in (values.get("context_segments") or [])
        )
        interrupts = list(getattr(snapshot, "interrupts", None) or ())
        review_payload: dict[str, Any] | None = None
        if interrupts:
            raw_value = interrupts[0].value
            review_payload = raw_value if isinstance(raw_value, dict) else {"value": raw_value}
        status = "pending_review" if interrupts else str(values.get("status") or "")
        return GraphRun(
            task_id=task_id,
            title=str(values.get("title") or ""),
            goal=str(values.get("goal") or ""),
            plan=dict(values.get("plan") or {}),
            result=dict(values.get("result") or {}),
            critique=critique,
            rounds=int(values.get("attempt") or 0),
            from_checkpoint=from_checkpoint,
            status=status,
            review=values.get("review"),
            review_payload=review_payload,
            retrieval=retrieval,
            context_segments=context_segments,
        )

    def run(self, context: VideoContext, goal: str) -> GraphRun:
        goal = goal.strip()
        if not goal:
            raise ValueError("goal must not be empty")
        chunks = build_chunks(context.segments, self.chunk_ms)
        retrieval = retrieve(goal, chunks, top_k=self.top_k, neighbor_radius=self.neighbor_radius)
        context_segments = tuple(segments_in_chunks(context.segments, retrieval.context_chunks))
        task_id = self.task_id(context, goal)
        config = self._config(task_id)

        snapshot = self._graph.get_state(config)
        values = dict(snapshot.values or {})
        if values.get("status") in TERMINAL_STATUSES and not snapshot.next:
            return self._snapshot_to_run(snapshot, from_checkpoint=True, task_id=task_id)

        # A redelivered job may already be waiting for a human. Only resume()
        # is allowed to resolve the interrupt. After an exception or process exit,
        # let LangGraph continue the pending node rather than resubmitting input.
        if getattr(snapshot, "interrupts", None):
            return self._snapshot_to_run(snapshot, from_checkpoint=True, task_id=task_id)
        initial = None if snapshot.next else self._initial_state(context, goal, task_id, retrieval, context_segments)
        self._graph.invoke(initial, config)
        snapshot = self._graph.get_state(config)
        return self._snapshot_to_run(snapshot, from_checkpoint=False, task_id=task_id)

    def committed_review(self, task_id: str) -> GraphRun | None:
        """Retrieve a finished review after a report or queue write was interrupted."""
        snapshot = self._graph.get_state(self._config(task_id))
        values = snapshot.values or {}
        if values.get("review") and values.get("status") in TERMINAL_STATUSES and not snapshot.next:
            return self._snapshot_to_run(snapshot, from_checkpoint=True, task_id=task_id)
        return None

    def resume(self, task_id: str, decision: str, note: str = "") -> GraphRun:
        """Resume a thread paused at human_review. Only the review node runs; earlier nodes are not replayed."""
        config = self._config(task_id)
        snapshot = self._graph.get_state(config)
        if not getattr(snapshot, "interrupts", None):
            raise ValueError(f"task {task_id} has no pending human review to resume")
        verdict = decision.strip().lower()
        if verdict not in {"accept", "reject"}:
            raise ValueError("decision must be 'accept' or 'reject'")
        self._graph.invoke(Command(resume={"decision": verdict, "note": note}), config)
        snapshot = self._graph.get_state(config)
        return self._snapshot_to_run(snapshot, from_checkpoint=True, task_id=task_id)


def _segment_to_state(segment: Segment) -> dict[str, Any]:
    return {
        "id": segment.id,
        "start_ms": segment.start_ms,
        "end_ms": segment.end_ms,
        "asr": segment.asr,
        "ocr": list(segment.ocr),
    }
