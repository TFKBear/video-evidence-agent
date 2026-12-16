from video_agent.chunking import build_chunks
from video_agent.models import Segment
from video_agent.retrieval import retrieve, segments_in_chunks


def _segments():
    return [
        Segment("s1", 0, 30_000, "今天先回顾顺序查找，它逐个比较数组元素。"),
        Segment("s2", 130_000, 170_000, "二分查找的前提是数组有序，并且需要随机访问。"),
        Segment("s3", 180_000, 230_000, "每次比较中间元素，根据大小缩小一半区间。"),
        Segment("s4", 300_000, 350_000, "二分查找的时间复杂度是 O(log n)，常见错误是边界写错。"),
        Segment("s5", 480_000, 520_000, "最后是一个与查找无关的课程通知。"),
    ]


def test_chunks_group_by_time_bucket_and_keep_order():
    chunks = build_chunks(_segments(), chunk_ms=120_000)
    assert [chunk.id for chunk in chunks] == ["c0", "c1", "c2", "c4"]
    assert chunks[0].segment_ids == ("s1",)
    assert chunks[1].segment_ids == ("s2", "s3")
    assert "二分查找" in chunks[1].text


def test_ranking_prefers_relevant_chunks_and_neighbor_expansion_is_bounded():
    chunks = build_chunks(_segments(), chunk_ms=120_000)
    result = retrieve("二分查找的前提、步骤、复杂度和常见错误", chunks, top_k=2, neighbor_radius=1)

    assert set(result.top_chunk_ids) == {"c1", "c2"}
    assert [chunk.id for chunk in result.context_chunks] == ["c0", "c1", "c2", "c4"]
    assert result.scores["c1"] > result.scores["c4"]

    plain = retrieve("二分查找的前提、步骤、复杂度和常见错误", chunks, top_k=2, neighbor_radius=0)
    assert [chunk.id for chunk in plain.context_chunks] == sorted(plain.top_chunk_ids, key=lambda cid: int(cid[1:]))


def test_segments_in_chunks_resolves_context_segments_in_time_order():
    segments = _segments()
    chunks = build_chunks(segments, chunk_ms=120_000)
    result = retrieve("二分查找", chunks, top_k=1, neighbor_radius=0)
    selected = segments_in_chunks(tuple(segments), result.context_chunks)
    assert [segment.id for segment in selected] == ["s4"]
