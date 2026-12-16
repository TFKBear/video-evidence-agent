from video_agent.evidence import critique_result, verify_evidence
from video_agent.models import Segment

SEGMENTS = {
    "s1": Segment(
        "s1",
        120_000,
        170_000,
        "二分查找的时间复杂度是 O(log n)",
        ("时间复杂度 O(log n)",),
    )
}


def test_valid_quote_passes_for_asr_and_ocr():
    assert verify_evidence(
        {"segment_id": "s1", "source": "ASR", "quote": "时间复杂度是 O(log n)"}, SEGMENTS
    ) == []
    assert verify_evidence(
        {"segment_id": "s1", "source": "OCR", "quote": "O(log n)"}, SEGMENTS
    ) == []
    assert verify_evidence(
        {"segment_id": "s1", "source": "ASR+OCR", "quote": "二分查找 / O(log n)"}, SEGMENTS
    ) == []


def test_bad_quote_source_segment_and_timestamp_are_rejected():
    assert verify_evidence(
        {"segment_id": "s1", "source": "ASR", "quote": "复杂度是 O(n)"}, SEGMENTS
    )
    assert verify_evidence(
        {"segment_id": "s1", "source": "WEB", "quote": "O(log n)"}, SEGMENTS
    )
    assert verify_evidence(
        {"segment_id": "s9", "source": "ASR", "quote": "O(log n)"}, SEGMENTS
    )
    assert verify_evidence(
        {"segment_id": "s1", "source": "ASR", "quote": "O(log n)", "timestamp_ms": 170_000}, SEGMENTS
    )


def test_critique_requires_evidence_and_checks_numbers_against_quotes():
    good = {
        "summary": "二分查找很快",
        "claims": [
            {"text": "复杂度为 O(log n)", "evidence": [{"segment_id": "s1", "source": "ASR", "quote": "O(log n)"}]}
        ],
    }
    assert critique_result(good, SEGMENTS).passed is True

    missing_evidence = {"summary": "x", "claims": [{"text": "没有证据", "evidence": []}]}
    verdict = critique_result(missing_evidence, SEGMENTS)
    assert verdict.passed is False
    assert any("at least one evidence" in error for error in verdict.errors)

    number_mismatch = {
        "summary": "x",
        "claims": [
            {"text": "查找需要 5 次比较", "evidence": [{"segment_id": "s1", "source": "ASR", "quote": "O(log n)"}]}
        ],
    }
    verdict = critique_result(number_mismatch, SEGMENTS)
    assert verdict.passed is False
    assert any("number '5'" in error for error in verdict.errors)

    fabricated = {
        "summary": "x",
        "claims": [
            {"text": "复杂度是线性的", "evidence": [{"segment_id": "s1", "source": "ASR", "quote": "复杂度是线性的"}]}
        ],
    }
    assert critique_result(fabricated, SEGMENTS).passed is False
