# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Persistent session memory store and asynchronous memory consolidation."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.observability import get_tracer, log_intent, log_outcome, logger, redact_pii

DEFAULT_MEMORY_DB_PATH = Path("data/pba_tenders.db")
_tracer = get_tracer()


def _init_memory_table(db_path: Path = DEFAULT_MEMORY_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS session_memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            bulletin_number INTEGER,
            summary TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def persist_session_memory_sync(
    session_id: str,
    user_id: str,
    summary: str,
    bulletin_number: int | None = None,
    db_path: Path = DEFAULT_MEMORY_DB_PATH,
) -> dict[str, Any]:
    """Persist a PII-scrubbed session memory summary into SQLite."""
    clean_summary = redact_pii(summary.strip())
    if not clean_summary:
        return {"status": "skipped", "reason": "empty_summary"}

    conn = _init_memory_table(db_path)
    try:
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO session_memories (session_id, user_id, bulletin_number, summary, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, user_id, bulletin_number, clean_summary, now),
        )
        conn.commit()
        return {"status": "success", "session_id": session_id, "created_at": now}
    finally:
        conn.close()


def query_session_memories(
    limit: int = 5,
    user_id: str | None = None,
    db_path: Path = DEFAULT_MEMORY_DB_PATH,
) -> dict[str, Any]:
    """Retrieve recent consolidated session memories from SQLite."""
    if not db_path.exists():
        return {"status": "no_match", "memories": []}
    conn = _init_memory_table(db_path)
    conn.row_factory = sqlite3.Row
    try:
        if user_id:
            rows = conn.execute(
                "SELECT * FROM session_memories WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM session_memories ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        if not rows:
            return {"status": "no_match", "memories": []}
        return {"status": "success", "memories": [dict(r) for r in rows]}
    finally:
        conn.close()


class AsyncMemoryManager:
    """Schedule non-blocking background memory consolidation tasks."""

    def __init__(self, db_path: Path = DEFAULT_MEMORY_DB_PATH) -> None:
        self.db_path = db_path
        self._pending_tasks: set[asyncio.Task[Any]] = set()

    async def _consolidate(
        self,
        session_id: str,
        user_id: str,
        summary: str,
        bulletin_number: int | None = None,
    ) -> dict[str, Any]:
        start_ts = log_intent("memory.async_consolidate", session_id=session_id, user_id=user_id)
        with _tracer.start_as_current_span("memory.async_consolidate") as span:
            span.set_attribute("session.id", session_id)
            try:
                res = await asyncio.to_thread(
                    persist_session_memory_sync,
                    session_id,
                    user_id,
                    summary,
                    bulletin_number,
                    self.db_path,
                )
                span.set_attribute("memory.status", res.get("status", "unknown"))
                log_outcome(
                    "memory.async_consolidate",
                    start_ts,
                    status=res.get("status", "success"),
                    session_id=session_id,
                )
                return res
            except Exception as exc:
                logger.warning(
                    f"Async memory consolidation failed: {exc}",
                    extra={"phase": "outcome", "action": "memory.async_consolidate", "status": "error"},
                )
                return {"status": "error", "message": str(exc)}

    def schedule_consolidation(
        self,
        session_id: str,
        user_id: str,
        summary: str,
        bulletin_number: int | None = None,
    ) -> asyncio.Task[Any]:
        """Fire-and-forget async memory consolidation so UI/agent responses are never blocked."""
        task = asyncio.create_task(
            self._consolidate(
                session_id=session_id,
                user_id=user_id,
                summary=summary,
                bulletin_number=bulletin_number,
            )
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return task


memory_manager = AsyncMemoryManager()
