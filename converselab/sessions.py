"""In-memory conversation sessions with time-to-live expiry.

Privacy by design: sessions live only in process memory, expire after SESSION_TTL_MIN minutes
of inactivity, and are never written to disk. Restarting the server forgets everything.
A multi-worker deployment would need a shared store (e.g. Redis with a TTL) instead.
"""
from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field


@dataclass
class Turn:
    role: str      # "user" | "assistant"
    content: str
    lang: str
    ts: float = field(default_factory=time.time)


@dataclass
class Session:
    id: str
    language: str                       # "en" | "hi" | "auto"
    max_turns: int
    created: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)
    safety_flagged: bool = False
    n_user_turns: int = 0
    history: deque = field(default=None)

    def __post_init__(self):
        # A "turn" here is one message; keep max_turns user+assistant *pairs*.
        self.history = deque(maxlen=2 * self.max_turns)

    def add(self, role: str, content: str, lang: str) -> None:
        self.history.append(Turn(role, content, lang))
        if role == "user":
            self.n_user_turns += 1
        self.last_active = time.time()

    def messages(self) -> list[dict]:
        return [{"role": t.role, "content": t.content} for t in self.history]


class SessionNotFound(KeyError):
    pass


class SessionStore:
    def __init__(self, ttl_min: int = 30, max_sessions: int = 200, history_turns: int = 6):
        self.ttl_s = ttl_min * 60
        self.max_sessions = max_sessions
        self.history_turns = history_turns
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def _purge(self) -> None:
        now = time.time()
        for sid in [s.id for s in self._sessions.values() if now - s.last_active > self.ttl_s]:
            del self._sessions[sid]
        # If still over capacity, drop the least recently used sessions.
        while len(self._sessions) >= self.max_sessions:
            oldest = min(self._sessions.values(), key=lambda s: s.last_active)
            del self._sessions[oldest.id]

    def create(self, language: str = "auto") -> Session:
        with self._lock:
            self._purge()
            s = Session(id=uuid.uuid4().hex, language=language, max_turns=self.history_turns)
            self._sessions[s.id] = s
            return s

    def get(self, sid: str) -> Session:
        with self._lock:
            self._purge()
            s = self._sessions.get(sid)
            if s is None:
                raise SessionNotFound(sid)
            s.last_active = time.time()
            return s

    def delete(self, sid: str) -> bool:
        with self._lock:
            return self._sessions.pop(sid, None) is not None

    def __len__(self) -> int:
        return len(self._sessions)
