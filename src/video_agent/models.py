from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Segment:
    id: str
    start_ms: int
    end_ms: int
    asr: str = ""
    ocr: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.id or not self.id.strip():
            raise ValueError("segment id must not be empty")
        if self.start_ms < 0 or self.end_ms <= self.start_ms:
            raise ValueError(f"invalid time range for segment {self.id}")
        object.__setattr__(self, "ocr", tuple(str(item) for item in self.ocr if str(item).strip()))
        object.__setattr__(self, "asr", str(self.asr or "").strip())

    def contains(self, timestamp_ms: int) -> bool:
        return self.start_ms <= timestamp_ms < self.end_ms

    def source_text(self, source: str) -> str:
        normalized = source.strip().upper()
        if normalized == "ASR":
            return self.asr
        if normalized == "OCR":
            return "\n".join(self.ocr)
        if normalized == "ASR+OCR":
            return "\n".join([self.asr, *self.ocr])
        return ""


@dataclass(frozen=True)
class Chunk:
    id: str
    start_ms: int
    end_ms: int
    segment_ids: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class VideoContext:
    title: str
    duration_ms: int
    segments: tuple[Segment, ...]

    def segment_map(self) -> dict[str, Segment]:
        return {segment.id: segment for segment in self.segments}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VideoContext":
        if not isinstance(data, dict):
            raise ValueError("context json must be an object")
        title = str(data.get("title") or "未命名视频").strip()
        raw_segments = data.get("segments")
        if not isinstance(raw_segments, list) or not raw_segments:
            raise ValueError("context must contain a non-empty segments array")
        segments: list[Segment] = []
        for raw in raw_segments:
            if not isinstance(raw, dict):
                raise ValueError("each segment must be an object")
            segments.append(
                Segment(
                    id=str(raw.get("id") or ""),
                    start_ms=int(raw.get("start_ms")),
                    end_ms=int(raw.get("end_ms")),
                    asr=str(raw.get("asr") or ""),
                    ocr=tuple(raw.get("ocr") or ()),
                )
            )
        segments.sort(key=lambda item: (item.start_ms, item.end_ms, item.id))
        ids = [item.id for item in segments]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate segment id")
        duration_ms = int(data.get("duration_ms") or max(item.end_ms for item in segments))
        if duration_ms <= 0:
            raise ValueError("duration_ms must be positive")
        return cls(title=title, duration_ms=duration_ms, segments=tuple(segments))


def format_time(ms: int) -> str:
    seconds = max(0, int(ms)) // 1000
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"
