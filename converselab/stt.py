"""Speech-to-text with faster-whisper.

Why faster-whisper (CTranslate2 re-implementation of OpenAI Whisper):
* Same multilingual Whisper weights (99 languages incl. Hindi; built-in language identification).
* int8 quantisation on CPU: roughly 4x less memory than the PyTorch reference implementation and
  much faster, which matters on a laptop. Runs on Apple Silicon CPU without CUDA.
* Decodes audio through PyAV (bundled FFmpeg libraries), so browser recordings (WebM/Opus),
  WAV, MP3 and M4A all work without a system FFmpeg install.
* Built-in Silero VAD filter skips silence, which reduces hallucinated text on quiet audio.

Alternatives (see docs/LEARNING_GUIDE.md): openai-whisper (reference, slower), mlx-whisper (fast on
Apple GPU, Mac-only), whisper.cpp, AI4Bharat IndicConformer (stronger on Indian languages but
heavier setup), and cloud APIs.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import asdict, dataclass, field

log = logging.getLogger(__name__)

MIN_DURATION_S = 0.5
MAX_DURATION_S = 120.0


class STTError(Exception):
    """A user-facing problem with the audio (empty, too short, no speech...)."""


@dataclass
class Transcript:
    text: str
    language: str
    language_probability: float
    duration_s: float
    avg_logprob: float
    no_speech_prob: float
    warnings: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class WhisperTranscriber:
    def __init__(self, model_size: str = "small", device: str = "cpu", compute_type: str = "int8",
                 beam_size: int = 5):
        self.model_size, self.device, self.compute_type, self.beam_size = model_size, device, compute_type, beam_size
        self._model = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load(self):
        with self._lock:  # load once, even if two requests arrive together
            if self._model is None:
                from faster_whisper import WhisperModel

                log.info("loading faster-whisper %s (%s, %s)", self.model_size, self.device, self.compute_type)
                self._model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        return self._model

    def transcribe(self, audio_path: str, language: str | None = None) -> Transcript:
        """language: 'en', 'hi' or None for automatic language identification."""
        model = self._load()
        try:
            segments, info = model.transcribe(
                audio_path,
                language=language,
                beam_size=self.beam_size,
                vad_filter=True,                      # drop silence before decoding
                condition_on_previous_text=False,     # limits repetition loops on short clips
                temperature=0.0,
            )
            segments = list(segments)                 # the generator does the actual decoding
        except Exception as exc:  # corrupt / unsupported file
            raise STTError(f"Could not decode the audio file ({type(exc).__name__}).") from exc

        duration = float(getattr(info, "duration", 0.0) or 0.0)
        if duration < MIN_DURATION_S:
            raise STTError("The recording is too short. Please speak for at least a second.")
        if duration > MAX_DURATION_S:
            raise STTError(f"The recording is longer than {int(MAX_DURATION_S)} seconds.")

        text = " ".join(s.text.strip() for s in segments).strip()
        if not text:
            raise STTError("No speech was detected. Please check your microphone and try again.")

        avg_logprob = sum(s.avg_logprob for s in segments) / len(segments)
        no_speech = max(s.no_speech_prob for s in segments)
        warnings = []
        if avg_logprob < -1.0:
            warnings.append("low_confidence_transcript")
        if no_speech > 0.6:
            warnings.append("possibly_no_speech")
        if language is None and info.language_probability < 0.5:
            warnings.append("uncertain_language")
        if language is None and info.language not in ("en", "hi"):
            # Whisper sometimes labels Hinglish as Urdu ('ur') or another language.
            warnings.append(f"unexpected_language:{info.language}")
        return Transcript(text, info.language, round(float(info.language_probability), 3), round(duration, 2),
                          round(avg_logprob, 3), round(no_speech, 3), warnings)
