"""Settings, read once from environment variables (and an optional .env file).

Nothing secret is hard-coded: API keys only ever come from the environment.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is optional; without it, export variables in your shell instead.
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


@dataclass
class Settings:
    # --- LLM: any OpenAI-compatible /chat/completions endpoint. Empty base URL = offline mode. ---
    llm_base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL"))
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct"))
    llm_temperature: float = field(default_factory=lambda: float(_env("LLM_TEMPERATURE", "0.3")))
    llm_max_tokens: int = field(default_factory=lambda: _env_int("LLM_MAX_TOKENS", 300))
    llm_timeout_s: int = field(default_factory=lambda: _env_int("LLM_TIMEOUT_S", 60))

    # --- Speech-to-text (faster-whisper) ---
    stt_model: str = field(default_factory=lambda: _env("STT_MODEL", "small"))
    stt_device: str = field(default_factory=lambda: _env("STT_DEVICE", "cpu"))
    stt_compute_type: str = field(default_factory=lambda: _env("STT_COMPUTE_TYPE", "int8"))
    stt_beam_size: int = field(default_factory=lambda: _env_int("STT_BEAM_SIZE", 5))

    # --- Text-to-speech ---
    tts_engine: str = field(default_factory=lambda: _env("TTS_ENGINE", "edge"))  # edge | say | none
    tts_voice_en: str = field(default_factory=lambda: _env("TTS_VOICE_EN", "en-IN-NeerjaNeural"))
    tts_voice_hi: str = field(default_factory=lambda: _env("TTS_VOICE_HI", "hi-IN-SwaraNeural"))
    say_voice_en: str = field(default_factory=lambda: _env("SAY_VOICE_EN", "Rishi"))
    say_voice_hi: str = field(default_factory=lambda: _env("SAY_VOICE_HI", "Lekha"))

    # --- RAG ---
    kb_dir: Path = field(default_factory=lambda: Path(_env("KB_DIR", str(ROOT / "data" / "kb"))))
    index_dir: Path = field(default_factory=lambda: Path(_env("INDEX_DIR", str(ROOT / "data" / "index"))))
    embedding_backend: str = field(default_factory=lambda: _env("EMBEDDING_BACKEND", "e5"))  # e5 | tfidf
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "intfloat/multilingual-e5-small"))
    chunk_chars: int = field(default_factory=lambda: _env_int("CHUNK_CHARS", 600))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 100))
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 3))
    min_score: float = field(default_factory=lambda: float(_env("MIN_SCORE", "0.0")))

    # --- Sessions, privacy, logging ---
    session_ttl_min: int = field(default_factory=lambda: _env_int("SESSION_TTL_MIN", 30))
    max_sessions: int = field(default_factory=lambda: _env_int("MAX_SESSIONS", 200))
    history_turns: int = field(default_factory=lambda: _env_int("HISTORY_TURNS", 6))
    max_upload_mb: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_MB", 10))
    log_dir: Path = field(default_factory=lambda: Path(_env("LOG_DIR", str(ROOT / "logs"))))
    log_content: bool = field(default_factory=lambda: _env_bool("LOG_CONTENT", False))

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_base_url)


def get_settings() -> Settings:
    return Settings()
