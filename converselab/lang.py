"""Language utilities for English, Hindi (Devanagari) and romanised Hindi / Hinglish."""
from __future__ import annotations

import re
import unicodedata

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_LATIN = re.compile(r"[A-Za-z]")
_NUKTA = "़"

SUPPORTED = {"en": "English", "hi": "Hindi"}

# Common function words of romanised Hindi. One hit marks a Latin-script sentence as Hinglish.
HINGLISH_MARKERS = {
    "hai", "hain", "nahi", "nahin", "kuch", "bahut", "mujhe", "mera", "meri", "mere", "roz",
    "kabhi", "bilkul", "thoda", "zyada", "jyada", "haan", "lagta", "lagti", "hota", "hoti",
    "raha", "rahi", "tha", "thi", "kya", "kaise", "neend", "aksar", "kyun", "karun", "karna",
}


def normalize(text: str) -> str:
    """Lower-case, unify Unicode forms, drop nukta and punctuation, collapse whitespace.

    Dropping the nukta makes the two common spellings "ज़्यादा" and "ज्यादा" identical.
    """
    text = unicodedata.normalize("NFD", (text or "").lower()).replace(_NUKTA, "")
    text = unicodedata.normalize("NFC", text)
    text = text.replace("।", " ").replace("॥", " ")  # danda, double danda
    text = re.sub(r"[^\w\sऀ-ॿ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def script_profile(text: str) -> dict:
    """Share of Devanagari vs Latin letters in a text."""
    dev = len(_DEVANAGARI.findall(text))
    lat = len(_LATIN.findall(text))
    total = dev + lat
    if total == 0:
        return {"devanagari": 0.0, "latin": 0.0, "letters": 0}
    return {"devanagari": dev / total, "latin": lat / total, "letters": total}


def detect_language(text: str) -> str:
    """'en', 'hi' (Devanagari), 'hi-Latn' (romanised Hindi / Hinglish) or 'unknown'."""
    prof = script_profile(text)
    if prof["letters"] == 0:
        return "unknown"
    if prof["devanagari"] > 0.3:
        return "hi"
    words = set(re.findall(r"[a-z]+", text.lower()))
    return "hi-Latn" if words & HINGLISH_MARKERS else "en"


def reply_language(requested: str, detected: str) -> str:
    """Language the assistant should answer in.

    An explicit choice in the UI wins. In 'auto' mode Hindi or Hinglish input gets a Hindi
    (Devanagari) reply, because the Hindi TTS voices read Devanagari far better than romanised text.
    """
    if requested in SUPPORTED:
        return requested
    return "hi" if detected in ("hi", "hi-Latn") else "en"


def language_consistent(text: str, expected: str, threshold: float = 0.6) -> bool:
    """Is the reply written in the expected script?

    Hindi replies may legitimately contain English terms (e.g. "Tele-MANAS", "CBT"), hence a
    threshold rather than 100 %. Digits and punctuation are ignored.
    """
    prof = script_profile(text)
    if prof["letters"] == 0:
        return False
    share = prof["devanagari"] if expected == "hi" else prof["latin"]
    return share >= threshold
