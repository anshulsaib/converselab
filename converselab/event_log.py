"""Structured JSON-lines event log (one line per request/turn/error).

By default no user text or model text is written, only metadata (timings, language, model,
retrieved document ids, flags, error types). Set LOG_CONTENT=true for local debugging with
synthetic data only. Session ids are hashed so log lines cannot be joined back to a live session.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path


class EventLog:
    def __init__(self, log_dir: Path, log_content: bool = False):
        self.path = Path(log_dir) / "events.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.log_content = log_content
        self._lock = threading.Lock()

    @staticmethod
    def anon(session_id: str | None) -> str | None:
        return hashlib.sha256(session_id.encode()).hexdigest()[:12] if session_id else None

    def write(self, event: str, session_id: str | None = None, content: dict | None = None, **fields) -> None:
        rec = {"ts": round(time.time(), 3), "event": event, "session": self.anon(session_id), **fields}
        if self.log_content and content:
            rec["content"] = content
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
