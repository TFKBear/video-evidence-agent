from __future__ import annotations

import json

SYSTEM_PROMPT = (
    "你是严谨的长视频证据分析 Agent。你只能使用用户提供的时序片段，不得补充片段之外的知识或经历；"
    "所有结论都必须绑定可核验的原文证据。所有输出都必须是合法 JSON，不要输出代码块或额外解释。"
)


def context_block(segments: list) -> str:
    lines: list[str] = []
    for segment in segments:
        lines.append(f"[{segment.id} {segment.start_ms}ms-{segment.end_ms}ms]")
        lines.append(f"ASR: {segment.asr or '（无）'}")
        if segment.ocr:
            lines.append("OCR: " + " | ".join(segment.ocr))
        lines.append("")
    return "\n".join(lines).strip()


def planner_prompt(goal: str, context_text: str) -> str:
    return (
        "请把下面的视频分析目标拆解为不超过 3 个可验证的子任务，输出 json："
    '{"tasks":[{"id":"t1","question":"..."}]}。\n'
        f"分析目标：{goal}\n\n可用时序片段：\n{context_text}"
    )


def executor_prompt(goal: str, plan: dict, context_text: str, feedback: list[str] | None = None) -> str:
    feedback_block = ""
    if feedback:
        feedback_block = (
            "\n上一轮结果未通过校验，请只针对以下问题修订并重新输出完整 json：\n"
            + "\n".join(f"- {item}" for item in feedback)
            + "\n"
        )
    return (
        "请基于给定时序片段完成视频分析，只输出 json 对象，结构如下：\n"
        '{"summary":"总体结论","claims":[{"text":"一条可核验的结论",'
        '"evidence":[{"segment_id":"s3","source":"ASR|OCR|ASR+OCR","quote":"逐字摘录的原文"}]}],'
        '"suggestions":["可选建议"]}\n'
        "要求：\n"
        "1. 每条 claim 至少 1 条 evidence；evidence 的 segment_id 必须来自下面片段列表。\n"
        "2. quote 必须从对应 segment 的 ASR 或 OCR 文本中逐字复制，不得改写、翻译或补字；ASR+OCR 用 \" / \" 分隔两段原文。\n"
        "3. claim 中出现的数字必须能在它自己的 evidence quote 中找到。\n"
        "4. 不要写片段里没有的内容；最多 6 条 claims，保持简洁。\n"
        f"分析目标：{goal}\n子任务：{json.dumps(plan, ensure_ascii=False)}\n{feedback_block}\n可用时序片段：\n{context_text}"
    )
