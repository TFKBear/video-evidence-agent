"""Local OpenAI-compatible stub for offline end-to-end verification.

It speaks the same /chat/completions JSON protocol the DeepSeekClient calls, but responses are
scripted, so the HTTP path, LangGraph routing, deterministic Critic and SqliteSaver checkpoints run
for real without a model API key. Modes:
  happy      - planner then one valid executor response
  retry      - planner, invalid first executor response, valid revision after Critic feedback
  exhausted  - planner then two invalid executor responses, ending in a human-review interrupt
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAN = {
    "tasks": [
        {"id": "t1", "question": "二分查找的前提与复杂度"},
        {"id": "t2", "question": "循环实现的边界与常见错误"},
    ]
}

VALID = {
    "summary": "二分查找要求数组有序且支持随机访问；循环实现要注意边界更新，时间复杂度 O(log n)。",
    "claims": [
        {
            "text": "二分查找有两个前提：数组必须是有序的，而且需要支持随机访问。",
            "evidence": [
                {
                    "segment_id": "s3",
                    "source": "ASR",
                    "quote": "二分查找有两个前提：数组必须是有序的，而且需要支持随机访问。",
                }
            ],
        },
        {
            "text": "二分查找的时间复杂度是 O(log n)，空间复杂度是 O(1)。",
            "evidence": [
                {
                    "segment_id": "s5",
                    "source": "ASR",
                    "quote": "二分查找的时间复杂度是 O(log n)，空间复杂度是 O(1)。",
                }
            ],
        },
    ],
    "suggestions": ["用有序数组练习题验证 left 与 right 的更新条件。"],
}

INVALID = {
    "summary": "编造的结果：二分查找不需要数组有序。",
    "claims": [
        {
            "text": "二分查找不需要数组有序",
            "evidence": [
                {"segment_id": "s3", "source": "ASR", "quote": "二分查找不需要数组有序"}
            ],
        }
    ],
    "suggestions": [],
}


class Handler(BaseHTTPRequestHandler):
    mode = "retry"

    def log_message(self, fmt, *args):
        return

    def _payload_for(self, user_prompt: str):
        if "拆解为不超过 3 个" in user_prompt:
            return PLAN
        if self.mode == "happy":
            return VALID
        if self.mode == "exhausted":
            return INVALID
        return VALID if "上一轮结果未通过校验" in user_prompt else INVALID

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            body = {}
        user_prompt = ""
        for message in body.get("messages") or []:
            if message.get("role") == "user":
                user_prompt = message.get("content") or ""
        payload = self._payload_for(user_prompt)
        content = json.dumps(payload, ensure_ascii=False)
        response = {
            "id": "mock-chatcmpl",
            "object": "chat.completion",
            "model": body.get("model", "mock"),
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 40, "total_tokens": 90},
        }
        data = json.dumps(response, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scripted OpenAI-compatible stub for local verification")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--mode", choices=["happy", "retry", "exhausted"], default="retry")
    args = parser.parse_args()
    Handler.mode = args.mode
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"mock_deepseek_listening port={args.port} mode={args.mode}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
