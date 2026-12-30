from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Protocol


class SessionStore(Protocol):
    """Persistence port for stateful multi-turn sessions."""

    def get(self, session_id: str) -> dict[str, Any] | None: ...

    def save(self, session_id: str, payload: dict[str, Any]) -> None: ...

    def delete(self, session_id: str) -> None: ...

    def count(self) -> int: ...


class InMemorySessionStore:
    """Thread-safe bounded LRU + TTL in-memory session store (OOM-safe under high concurrency)."""

    def __init__(self, *, max_sessions: int = 10_000, ttl_seconds: float = 3600.0) -> None:
        self.max_sessions = max(1, max_sessions)
        self.ttl_seconds = max(1.0, ttl_seconds)
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()

    def _evict_expired(self, now: float) -> None:
        expired = [sid for sid, (ts, _) in self._entries.items() if (now - ts) > self.ttl_seconds]
        for sid in expired:
            del self._entries[sid]

    def get(self, session_id: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            self._evict_expired(now)
            item = self._entries.get(session_id)
            if item is None:
                return None
            _, payload = item
            self._entries.move_to_end(session_id)
            self._entries[session_id] = (now, payload)
            return payload

    def save(self, session_id: str, payload: dict[str, Any]) -> None:
        now = time.monotonic()
        with self._lock:
            self._evict_expired(now)
            self._entries[session_id] = (now, payload)
            self._entries.move_to_end(session_id)
            while len(self._entries) > self.max_sessions:
                self._entries.popitem(last=False)

    def delete(self, session_id: str) -> None:
        with self._lock:
            self._entries.pop(session_id, None)

    def count(self) -> int:
        with self._lock:
            self._evict_expired(time.monotonic())
            return len(self._entries)


class SQLiteSessionStore:
    """Zero-dependency crash-safe WAL SQLite session store surviving process/pod restarts."""

    def __init__(self, db_path: Path | str, *, ttl_seconds: float = 86_400.0) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = max(1.0, ttl_seconds)
        self._lock = threading.RLock()
        with self._lock, contextlib.closing(self._connect()) as conn:
            with conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS intentgraph_sessions (
                        session_id TEXT PRIMARY KEY,
                        payload_json TEXT NOT NULL,
                        updated_at REAL NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_intentgraph_updated_at ON intentgraph_sessions(updated_at)"
                )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=10.0)

    def get(self, session_id: str) -> dict[str, Any] | None:
        cutoff = time.time() - self.ttl_seconds
        with self._lock, contextlib.closing(self._connect()) as conn:
            with conn:
                row = conn.execute(
                    "SELECT payload_json, updated_at FROM intentgraph_sessions WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                if row is None:
                    return None
                if float(row[1]) < cutoff:
                    conn.execute("DELETE FROM intentgraph_sessions WHERE session_id = ?", (session_id,))
                    return None
                return json.loads(row[0])

    def save(self, session_id: str, payload: dict[str, Any]) -> None:
        now = time.time()
        encoded = json.dumps(payload, ensure_ascii=False)
        with self._lock, contextlib.closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO intentgraph_sessions (session_id, payload_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    (session_id, encoded, now),
                )

    def delete(self, session_id: str) -> None:
        with self._lock, contextlib.closing(self._connect()) as conn:
            with conn:
                conn.execute("DELETE FROM intentgraph_sessions WHERE session_id = ?", (session_id,))

    def count(self) -> int:
        cutoff = time.time() - self.ttl_seconds
        with self._lock, contextlib.closing(self._connect()) as conn:
            with conn:
                conn.execute("DELETE FROM intentgraph_sessions WHERE updated_at < ?", (cutoff,))
                row = conn.execute("SELECT COUNT(*) FROM intentgraph_sessions").fetchone()
                return int(row[0]) if row else 0
