"""Evaluation metrics, implemented from scratch so every number is explainable in an interview.

WER = (S + D + I) / N over words; CER is the same over characters. Both come from the
Levenshtein (edit) distance between reference and hypothesis. They can exceed 1.0 when the
hypothesis has many insertions.
"""
from __future__ import annotations

import re
import statistics
import unicodedata

_PUNCT = re.compile(r"[^\w\sऀ-ॿ]")


def normalize_for_asr(text: str) -> str:
    """Normalisation applied to BOTH reference and hypothesis before scoring.

    Lower-case; strip punctuation, danda and nukta; collapse spaces. Without this, WER would
    punish "Hello," vs "hello" and the two common spellings of the same Hindi word.
    It does NOT transliterate: "stress" vs "स्ट्रेस" still counts as an error (a known limitation
    for code-mixed speech, discussed in the report).
    """
    t = unicodedata.normalize("NFD", text.lower()).replace("़", "")
    t = unicodedata.normalize("NFC", t).replace("।", " ").replace("॥", " ")
    t = _PUNCT.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def edit_distance(ref: list, hyp: list) -> int:
    """Levenshtein distance with a rolling single-row DP table: O(len(ref)*len(hyp)) time."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1,              # deletion
                         cur[j - 1] + 1,           # insertion
                         prev[j - 1] + (r != h))   # substitution (or match)
        prev = cur
    return prev[-1]


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize_for_asr(reference).split(), normalize_for_asr(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def cer(reference: str, hypothesis: str) -> float:
    ref = list(normalize_for_asr(reference).replace(" ", ""))
    hyp = list(normalize_for_asr(hypothesis).replace(" ", ""))
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def corpus_wer(pairs: list[tuple[str, str]]) -> float:
    """Corpus-level WER: total errors / total reference words (not the mean of per-sentence WER,
    which over-weights short sentences)."""
    errors = words = 0
    for ref, hyp in pairs:
        r, h = normalize_for_asr(ref).split(), normalize_for_asr(hyp).split()
        errors += edit_distance(r, h)
        words += len(r)
    return errors / words if words else 0.0


def corpus_cer(pairs: list[tuple[str, str]]) -> float:
    errors = chars = 0
    for ref, hyp in pairs:
        r = list(normalize_for_asr(ref).replace(" ", ""))
        h = list(normalize_for_asr(hyp).replace(" ", ""))
        errors += edit_distance(r, h)
        chars += len(r)
    return errors / chars if chars else 0.0


def recall_at_k(ranked_doc_ids: list[str], relevant: set[str], k: int) -> float:
    """1.0 if any relevant document appears in the top k (hit rate), else 0.0."""
    return 1.0 if set(ranked_doc_ids[:k]) & relevant else 0.0


def reciprocal_rank(ranked_doc_ids: list[str], relevant: set[str]) -> float:
    for i, d in enumerate(ranked_doc_ids, 1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def latency_summary(values_ms: list[float]) -> dict:
    if not values_ms:
        return {}
    v = sorted(values_ms)
    p95 = v[min(len(v) - 1, max(0, round(0.95 * len(v)) - 1))]
    return {"n": len(v), "mean": round(statistics.mean(v), 1), "p50": round(statistics.median(v), 1),
            "p95": round(p95, 1), "max": round(v[-1], 1)}
