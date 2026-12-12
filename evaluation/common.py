"""Helpers shared by the evaluation scripts: paths, result files, error log, environment info."""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EVAL_DIR = ROOT / "evaluation"
DATA_DIR = EVAL_DIR / "data"
RESULTS_DIR = EVAL_DIR / "results"
AUDIO_DIR = DATA_DIR / "audio"


def environment() -> dict:
    return {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}


def save_result(name: str, payload: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    payload = {"environment": environment(), **payload}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {path.relative_to(ROOT)}")
    return path


class ErrorLog:
    """Collects per-item failures so one bad sample never aborts a whole evaluation run."""

    def __init__(self, name: str):
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        self.path = RESULTS_DIR / f"errors_{name}.jsonl"
        self.path.write_text("", encoding="utf-8")
        self.count = 0

    def add(self, item_id: str, error: Exception | str, **extra) -> None:
        self.count += 1
        rec = {"item": item_id, "error": f"{type(error).__name__}: {error}" if isinstance(error, Exception) else error,
               **extra}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
