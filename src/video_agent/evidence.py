from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from .models import Segment

_NUMBER = re.compile(r"\d+(?:\.\d+)?%?")


def normalize(text: Any) -> str:
    value = unicodedata.normalize("NFKC", str(text or ""))
    return re.sub(r"\s+", " ", value).strip().casefold()


@dataclass(frozen=True)
class Critique:
    passed: bool
    errors: tuple[str, ...]
    checked_claims: int

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "errors": list(self.errors), "checked_claims": self.checked_claims}


def _quote_matches(segment: Segment, source: str, quote: str) -> bool:
    normalized_quote = normalize(quote)
    if not normalized_quote:
        return False
    source = source.strip().upper()
    if source == "ASR":
        return normalized_quote in normalize(segment.asr)
    if source == "OCR":
        return any(normalized_quote in normalize(frame) for frame in segment.ocr)
    if source == "ASR+OCR":
        parts = quote.split(" / ")
        if len(parts) != 2:
            return False
        left, right = normalize(parts[0]), normalize(parts[1])
        if not left or not right:
            return False
        return left in normalize(segment.asr) and any(right in normalize(frame) for frame in segment.ocr)
    return False


def verify_evidence(evidence: Any, segments_by_id: dict[str, Segment]) -> list[str]:
    if not isinstance(evidence, dict):
        return ["evidence must be an object"]
    errors: list[str] = []
    segment_id = str(evidence.get("segment_id") or "").strip()
    segment = segments_by_id.get(segment_id)
    if segment is None:
        return [f"evidence segment_id={segment_id or '<empty>'} not in retrieved context"]
    source = str(evidence.get("source") or "").strip().upper()
    if source not in {"ASR", "OCR", "ASR+OCR"}:
        errors.append(f"segment {segment_id}: source must be ASR, OCR or ASR+OCR (got {source or '<empty>'})")
    quote = str(evidence.get("quote") or "").strip()
    if not quote:
        errors.append(f"segment {segment_id}: quote is empty")
    elif not errors and not _quote_matches(segment, source, quote):
        errors.append(f"segment {segment_id}: quote not found verbatim in {source} text")
    timestamp_ms = evidence.get("timestamp_ms")
    if timestamp_ms is not None:
        try:
            if not segment.contains(int(timestamp_ms)):
                errors.append(f"segment {segment_id}: timestamp_ms={timestamp_ms} outside segment")
        except (TypeError, ValueError):
            errors.append(f"segment {segment_id}: timestamp_ms is not an integer")
    return errors


def critique_result(result: Any, allowed_segments: dict[str, Segment]) -> Critique:
    """Deterministic Critic: structure + evidence grounding + numbers must come from quotes."""
    errors: list[str] = []
    if not isinstance(result, dict):
        return Critique(False, ("result must be a JSON object",), 0)
    summary = result.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        errors.append("summary is missing or empty")
    claims = result.get("claims")
    if not isinstance(claims, list) or not claims:
        errors.append("claims must be a non-empty array")
        return Critique(False, tuple(errors), 0)

    for claim_index, claim in enumerate(claims, start=1):
        label = f"claim #{claim_index}"
        if not isinstance(claim, dict):
            errors.append(f"{label}: must be an object")
            continue
        text = claim.get("text")
        if not isinstance(text, str) or not text.strip():
            errors.append(f"{label}: text is missing or empty")
            text = ""
        evidence_list = claim.get("evidence")
        if not isinstance(evidence_list, list) or not evidence_list:
            errors.append(f"{label}: at least one evidence item is required")
            continue
        valid_quotes: list[str] = []
        for item in evidence_list:
            item_errors = verify_evidence(item, allowed_segments)
            if item_errors:
                errors.extend(f"{label}: {message}" for message in item_errors)
            elif isinstance(item, dict):
                valid_quotes.append(str(item.get("quote") or ""))
        if text and valid_quotes:
            quote_blob = " ".join(valid_quotes)
            for number in _NUMBER.findall(normalize(text)):
                if number not in quote_blob:
                    errors.append(f"{label}: number {number!r} in claim is not covered by its evidence quotes")
    suggestions = result.get("suggestions")
    if suggestions is not None and (
        not isinstance(suggestions, list) or any(not isinstance(item, str) for item in suggestions)
    ):
        errors.append("suggestions must be an array of strings when provided")
    return Critique(passed=not errors, errors=tuple(errors), checked_claims=len(claims))
