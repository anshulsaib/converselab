"""Shared test fixtures. Real Whisper / LLM / TTS are replaced by small fakes so the test suite
runs offline in seconds; the real components are exercised by the evaluation scripts."""
import io
import math
import struct
import wave
from pathlib import Path

import pytest

from converselab.config import ROOT, Settings
from converselab.llm import LLMResult
from converselab.rag import KnowledgeBase
from converselab.rag.embedders import TfidfEmbedder
from converselab.stt import STTError, Transcript


def make_wav(seconds: float = 1.0, freq: float = 440.0, rate: int = 16000, silent: bool = False) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        n = int(seconds * rate)
        amp = 0 if silent else 8000
        w.writeframes(b"".join(struct.pack("<h", int(amp * math.sin(2 * math.pi * freq * i / rate))) for i in range(n)))
    return buf.getvalue()


class FakeSTT:
    """Returns a scripted transcript; mimics WhisperTranscriber's error behaviour on short audio."""
    model_size = "fake"
    loaded = True

    def __init__(self, text="What is depression?", language="en"):
        self.text, self.language, self.calls = text, language, []

    def transcribe(self, path, language=None):
        self.calls.append((path, language))
        with wave.open(path) as w:
            duration = w.getnframes() / w.getframerate()
        if duration < 0.5:
            raise STTError("The recording is too short. Please speak for at least a second.")
        return Transcript(self.text, language or self.language, 0.99, round(duration, 2), -0.2, 0.01, [])


class FakeLLM:
    """Echoes the citation of the first context passage; can be scripted with fixed replies."""
    name = "fake"
    model = "fake-llm"

    def __init__(self, replies=None):
        self.replies = list(replies or [])
        self.calls = []

    def generate(self, messages, **kw):
        self.calls.append(messages)
        if self.replies:
            return LLMResult(self.replies.pop(0), self.model, 1.0)
        lang_hi = "Hindi" in messages[0]["content"].split("Reply ONLY in")[1][:30]
        text = "डिप्रेशन का इलाज संभव है [1]" if lang_hi else "Depression is treatable [1]."
        return LLMResult(text, self.model, 1.0)


class FakeTTS:
    name = "fake"
    mime = "audio/wav"

    async def synthesize(self, text, lang):
        return make_wav(0.2)


@pytest.fixture(scope="session")
def kb():
    k = KnowledgeBase(TfidfEmbedder())
    k.ingest_dir(ROOT / "data" / "kb")
    return k


@pytest.fixture
def settings(tmp_path: Path):
    s = Settings()
    s.log_dir = tmp_path / "logs"
    s.llm_base_url = ""
    return s


@pytest.fixture
def client(settings, kb):
    from fastapi.testclient import TestClient

    from converselab.main import create_app

    app = create_app(settings, kb=kb, llm=FakeLLM(), stt=FakeSTT(), tts=FakeTTS())
    with TestClient(app) as c:
        yield c
