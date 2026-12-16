from __future__ import annotations

import json
from pathlib import Path

from .models import VideoContext


def load_context(path: str | Path) -> VideoContext:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"input file not found: {file_path}")
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid json in {file_path}: {exc}") from exc
    return VideoContext.from_dict(data)
