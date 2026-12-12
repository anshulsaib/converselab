"""Text-to-speech.

Engines (TTS_ENGINE):
* "edge" (default): Microsoft Edge neural voices via the `edge-tts` package. Free, no API key,
  natural Hindi (hi-IN-SwaraNeural / MadhurNeural) and Indian-English voices; returns MP3.
  Needs internet and uses an unofficial endpoint, so it can break without notice.
* "say": macOS built-in `say` command. Fully offline; Hindi voice "Lekha", Indian-English
  "Rishi" (install extra voices in System Settings > Accessibility > Spoken Content). Returns WAV.
* "none": TTS disabled; the UI shows text only.
"""
from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import tempfile


class TTSError(Exception):
    pass


def clean_for_speech(text: str) -> str:
    """Remove things that sound bad when read aloud: citation markers, markdown, URLs."""
    text = re.sub(r"\[\d+(?:,\s*\d+)*\]", "", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[*_#`>]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


class EdgeTTS:
    name = "edge"
    mime = "audio/mpeg"

    def __init__(self, voice_en: str, voice_hi: str):
        import edge_tts  # noqa: F401  (fail early if not installed)

        self.voices = {"en": voice_en, "hi": voice_hi}

    async def synthesize(self, text: str, lang: str) -> bytes:
        import edge_tts

        text = clean_for_speech(text)
        if not text:
            raise TTSError("Nothing to speak.")
        communicate = edge_tts.Communicate(text, self.voices.get(lang, self.voices["en"]))
        chunks = []
        try:
            async for msg in communicate.stream():
                if msg["type"] == "audio":
                    chunks.append(msg["data"])
        except Exception as exc:
            raise TTSError(f"edge-tts failed ({type(exc).__name__}); check your internet connection.") from exc
        if not chunks:
            raise TTSError("edge-tts returned no audio.")
        return b"".join(chunks)


class MacSayTTS:
    name = "say"
    mime = "audio/wav"

    def __init__(self, voice_en: str, voice_hi: str):
        if shutil.which("say") is None:
            raise TTSError("The 'say' command is only available on macOS.")
        self.voices = {"en": voice_en, "hi": voice_hi}

    def _run(self, text: str, voice: str | None) -> bytes:
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            cmd = ["say", "--file-format=WAVE", "--data-format=LEI16@22050", "-o", path]
            if voice:
                cmd += ["-v", voice]
            subprocess.run(cmd + [text], check=True, capture_output=True, timeout=60)
            with open(path, "rb") as f:
                return f.read()
        finally:
            os.remove(path)

    async def synthesize(self, text: str, lang: str) -> bytes:
        text = clean_for_speech(text)
        if not text:
            raise TTSError("Nothing to speak.")
        voice = self.voices.get(lang)
        try:
            return await asyncio.to_thread(self._run, text, voice)
        except subprocess.CalledProcessError:
            # Voice not installed: fall back to the system default voice rather than failing.
            return await asyncio.to_thread(self._run, text, None)


class NoTTS:
    name = "none"
    mime = ""

    async def synthesize(self, text: str, lang: str) -> bytes:
        raise TTSError("Text-to-speech is disabled (TTS_ENGINE=none).")


def make_tts(settings):
    engine = settings.tts_engine
    if engine == "edge":
        return EdgeTTS(settings.tts_voice_en, settings.tts_voice_hi)
    if engine == "say":
        return MacSayTTS(settings.say_voice_en, settings.say_voice_hi)
    if engine == "none":
        return NoTTS()
    raise ValueError(f"Unknown TTS_ENGINE {engine!r} (use edge, say or none)")
