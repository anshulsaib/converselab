"""Tests for the real (non-fake) client code paths that don't need model weights."""
import subprocess
import shutil

import pytest

from converselab.llm import LLMError, OpenAICompatibleLLM


class _Resp:
    def __init__(self, status, payload):
        self.status_code, self._payload, self.text = status, payload, str(payload)

    def json(self):
        return self._payload


def test_openai_compatible_request_and_parsing(monkeypatch):
    sent = {}

    def fake_post(url, json, headers, timeout):
        sent.update(url=url, json=json, headers=headers)
        return _Resp(200, {"model": "m", "choices": [{"message": {"content": " नमस्ते "}}],
                           "usage": {"prompt_tokens": 5, "completion_tokens": 2}})

    monkeypatch.setattr("converselab.llm.requests.post", fake_post)
    llm = OpenAICompatibleLLM("https://example.org/v1/", "secret", "m", temperature=0.1, max_tokens=50)
    r = llm.generate([{"role": "user", "content": "hi"}], hits=[], lang="hi")
    assert r.text == "नमस्ते" and r.completion_tokens == 2
    assert sent["url"] == "https://example.org/v1/chat/completions"
    assert sent["headers"]["Authorization"] == "Bearer secret"
    assert set(sent["json"]) == {"model", "messages", "temperature", "max_tokens"}  # no stray kwargs sent


def test_openai_compatible_retries_then_fails(monkeypatch):
    calls = []
    monkeypatch.setattr("converselab.llm.time.sleep", lambda s: None)
    monkeypatch.setattr("converselab.llm.requests.post",
                        lambda *a, **k: calls.append(1) or _Resp(503, {"error": "busy"}))
    with pytest.raises(LLMError):
        OpenAICompatibleLLM("https://x/v1", "", "m", retries=1).generate([{"role": "user", "content": "x"}])
    assert len(calls) == 2


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg to create a WebM test file")
def test_browser_webm_recording_decodes(tmp_path):
    """MediaRecorder in Chrome produces WebM/Opus; check faster-whisper's decoder reads it at 16 kHz."""
    from faster_whisper.audio import decode_audio

    path = tmp_path / "rec.webm"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=300:duration=1.5",
                    "-ac", "1", "-c:a", "libopus", str(path)], check=True)
    audio = decode_audio(str(path), sampling_rate=16000)
    assert abs(len(audio) / 16000 - 1.5) < 0.1
