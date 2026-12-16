from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class CheckpointStore:
    """SQLite-backed task checkpoints: the durable source of truth for resuming and idempotent reuse."""

    def __init__(self, db_path: str | Path = "outputs/checkpoints.db") -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(str(self.path))
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS checkpoints (
                task_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                payload TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        self._connection.commit()

    def get(self, task_id: str) -> dict[str, Any] | None:
        row = self._connection.execute(
            "SELECT status, payload FROM checkpoints WHERE task_id = ?", (task_id,)
        ).fetchone()
        if row is None:
            return None
        status, payload = row
        try:
            return {"status": status, "payload": json.loads(payload)}
        except json.JSONDecodeError:
            return {"status": "corrupted", "payload": {}}

    def save(self, task_id: str, status: str, payload: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._connection.execute(
            """
            INSERT INTO checkpoints(task_id, status, payload, updated_at) VALUES (?, ?, ?, ?)
            ON CONFLICT(task_id) DO UPDATE SET status = excluded.status, payload = excluded.payload, updated_at = excluded.updated_at
            """,
            (task_id, status, json.dumps(payload, ensure_ascii=False), now),
        )
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()
