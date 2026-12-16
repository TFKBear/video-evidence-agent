from __future__ import annotations

from .models import Chunk, Segment


def build_chunks(segments: tuple[Segment, ...] | list[Segment], chunk_ms: int = 300_000) -> list[Chunk]:
    """Group ordered segments into fixed time buckets; summaries are deterministic excerpts."""
    if chunk_ms <= 0:
        raise ValueError("chunk_ms must be positive")
    buckets: dict[int, list[Segment]] = {}
    for segment in sorted(segments, key=lambda item: (item.start_ms, item.end_ms, item.id)):
        buckets.setdefault(segment.start_ms // chunk_ms, []).append(segment)
    chunks: list[Chunk] = []
    for index in sorted(buckets):
        bucket = buckets[index]
        start_ms = index * chunk_ms
        text = "\n".join(
            line
            for segment in bucket
            for line in (segment.asr, *segment.ocr)
            if line
        )
        chunks.append(
            Chunk(
                id=f"c{index}",
                start_ms=start_ms,
                end_ms=start_ms + chunk_ms,
                segment_ids=tuple(segment.id for segment in bucket),
                text=text,
            )
        )
    return chunks
