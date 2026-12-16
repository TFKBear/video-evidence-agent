from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from .models import Chunk, Segment

_ASCII_TOKEN = re.compile(r"[a-z0-9]+")
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_STOPWORDS = {
    "的", "了", "是", "和", "与", "及", "在", "有", "对", "把", "被", "就", "都", "也", "吗", "呢", "吧",
    "总结", "什么", "怎么", "如何", "哪些", "以及", "这个", "那个", "我们", "你们", "他们", "一下", "一个",
    "可以", "进行", "需要", "关于", "请", "从", "到", "中", "为", "用",
}


def tokenize(text: str) -> list[str]:
    lowered = (text or "").lower()
    tokens = [match.group() for match in _ASCII_TOKEN.finditer(lowered)]
    for match in _CJK_RUN.finditer(lowered):
        run = match.group()
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[index : index + 2] for index in range(len(run) - 1))
    return [token for token in tokens if token not in _STOPWORDS]


def score_chunk(query: str, chunk: Chunk) -> float:
    query_tokens = list(dict.fromkeys(tokenize(query)))
    if not query_tokens:
        return 0.0
    doc_tokens = Counter(tokenize(chunk.text))
    if not doc_tokens:
        return 0.0
    coverage = sum(1 for token in query_tokens if doc_tokens[token] > 0) / len(query_tokens)
    hits = sum(doc_tokens[token] for token in query_tokens)
    frequency = hits / (len(doc_tokens) + hits)
    return round(0.75 * coverage + 0.25 * frequency, 6)


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    scores: dict[str, float]
    top_chunk_ids: tuple[str, ...]
    context_chunks: tuple[Chunk, ...]


def retrieve(
    query: str,
    chunks: list[Chunk] | tuple[Chunk, ...],
    top_k: int = 3,
    neighbor_radius: int = 1,
) -> RetrievalResult:
    """Rank chunks by lexical coverage and optionally add time-neighbours to the analysis context."""
    ordered = sorted(chunks, key=lambda item: (item.start_ms, item.id))
    if not ordered:
        return RetrievalResult(query=query, scores={}, top_chunk_ids=(), context_chunks=())
    scores = {chunk.id: score_chunk(query, chunk) for chunk in ordered}
    ranked = sorted(ordered, key=lambda item: (-scores[item.id], item.start_ms, item.id))
    top = ranked[: max(1, top_k)]
    top_ids = [chunk.id for chunk in top]
    wanted_ids = set(top_ids)
    if neighbor_radius > 0:
        index_by_id = {chunk.id: index for index, chunk in enumerate(ordered)}
        for chunk_id in top_ids:
            center = index_by_id[chunk_id]
            for index in range(max(0, center - neighbor_radius), min(len(ordered), center + neighbor_radius + 1)):
                wanted_ids.add(ordered[index].id)
    context = tuple(chunk for chunk in ordered if chunk.id in wanted_ids)
    return RetrievalResult(
        query=query,
        scores=scores,
        top_chunk_ids=tuple(top_ids),
        context_chunks=context,
    )


def segments_in_chunks(context_segments: tuple[Segment, ...], chunks: tuple[Chunk, ...]) -> list[Segment]:
    by_id = {segment.id: segment for segment in context_segments}
    selected: list[Segment] = []
    for chunk in chunks:
        for segment_id in chunk.segment_ids:
            segment = by_id.get(segment_id)
            if segment is not None:
                selected.append(segment)
    selected.sort(key=lambda item: (item.start_ms, item.id))
    return selected
