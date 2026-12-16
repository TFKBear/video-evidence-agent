from __future__ import annotations

import json
import os
import re
import time
from typing import Any

import requests


class LLMError(RuntimeError):
    pass


class TransientLLMError(LLMError):
    pass


class PermanentLLMError(LLMError):
    pass


class DeepSeekClient:
    """Minimal DeepSeek Chat Completions client with JSON mode, bounded retries and usage accounting."""

    RETRIABLE_STATUS = {408, 429, 500, 502, 503, 504}

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "deepseek-chat",
        timeout_seconds: float = 120.0,
        max_attempts: int = 3,
    ) -> None:
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        if not self.api_key:
            raise ValueError("DEEPSEEK_API_KEY is not set")
        self.base_url = (base_url or os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max(1, max_attempts)
        self.calls = 0
        self.total_tokens = 0
        self.session = requests.Session()

    def chat_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> Any:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": temperature,
            "stream": False,
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last_error: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = self.session.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_seconds,
                )
            except requests.RequestException as exc:
                last_error = exc
                if attempt == self.max_attempts:
                    break
                time.sleep(min(2 ** (attempt - 1), 4))
                continue
            if response.status_code in self.RETRIABLE_STATUS:
                last_error = TransientLLMError(f"HTTP {response.status_code}: {response.text[:300]}")
                if attempt == self.max_attempts:
                    raise last_error
                time.sleep(min(2 ** (attempt - 1), 4))
                continue
            if response.status_code >= 400:
                raise PermanentLLMError(f"HTTP {response.status_code}: {response.text[:300]}")
            data = response.json()
            self.calls += 1
            usage = data.get("usage") or {}
            self.total_tokens += int(usage.get("total_tokens") or 0)
            content = data["choices"][0]["message"]["content"]
            return _parse_json_object(content)
        raise TransientLLMError(f"DeepSeek request failed after {self.max_attempts} attempts: {last_error}")


def _parse_json_object(content: str) -> Any:
    text = (content or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
        raise LLMError(f"model did not return valid JSON: {text[:200]}")
