from __future__ import annotations

from .agent import AgentRun
from .models import format_time


def render_report(run: AgentRun, title: str) -> str:
    lines: list[str] = []
    lines.append(f"# 视频证据分析报告 · {title}")
    lines.append("")
    lines.append(f"- 分析目标：{run.goal}")
    lines.append(f"- 任务编号：`{run.task_id}`")
    lines.append(f"- 运行轮次：{run.rounds}" + ("（命中检查点缓存，未重复调用模型）" if run.from_checkpoint else ""))
    if hasattr(run, "status"):
        lines.append(f"- 编排引擎：LangGraph StateGraph（任务状态：{run.status}）")
        if run.review:
            verdict = "接受（保留警告）" if run.review.get("accepted") else "退回"
            note = str(run.review.get("note") or "")
            lines.append(f"- 人工复核：{verdict}" + (f"（{note}）" if note else ""))
    lines.append(f"- 审核结果：{'通过' if run.critique.passed else '未通过（保留警告）'}")
    lines.append(f"- 检索命中块：{', '.join(run.retrieval.top_chunk_ids)}；进入上下文块：{', '.join(chunk.id for chunk in run.retrieval.context_chunks)}")
    lines.append("")
    lines.append("## 摘要")
    lines.append("")
    lines.append(str(run.result.get("summary") or "（无摘要）"))
    lines.append("")
    lines.append("## 结论与证据")
    lines.append("")
    claims = run.result.get("claims") if isinstance(run.result.get("claims"), list) else []
    for index, claim in enumerate(claims, start=1):
        if not isinstance(claim, dict):
            continue
        lines.append(f"### {index}. {claim.get('text', '')}")
        for item in claim.get("evidence") or []:
            if not isinstance(item, dict):
                continue
            segment_id = str(item.get("segment_id") or "?")
            source = str(item.get("source") or "?")
            quote = str(item.get("quote") or "").replace("\n", " ")
            lines.append(f"- `[{segment_id} · {source}]` \"{quote}\"")
        lines.append("")
    suggestions = run.result.get("suggestions")
    if isinstance(suggestions, list) and suggestions:
        lines.append("## 建议")
        lines.append("")
        for suggestion in suggestions:
            lines.append(f"- {suggestion}")
        lines.append("")
    lines.append("## 审核")
    lines.append("")
    if run.critique.passed:
        lines.append(f"确定性 Critic 检查通过（共核对 {run.critique.checked_claims} 条结论的证据）。")
    else:
        lines.append("Critic 未通过，系统保留以下警告而不是把结果当作完全可靠：")
        for error in run.critique.errors:
            lines.append(f"- {error}")
    lines.append("")
    lines.append("## 上下文片段")
    lines.append("")
    for segment in run.context_segments:
        lines.append(f"- `{segment.id}` {format_time(segment.start_ms)}–{format_time(segment.end_ms)}")
    lines.append("")
    return "\n".join(lines)
