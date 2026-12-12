"""LLM clients.

`OpenAICompatibleLLM` talks to any server that implements the OpenAI Chat Completions API:
* Hugging Face Inference Providers router  https://router.huggingface.co/v1  (HF token)
* Ollama on your Mac                       http://localhost:11434/v1        (no key, fully local)
* Groq, OpenAI, Together, vLLM, LM Studio ...

One client, many providers: switching model is a change to .env, not to code.

`OfflineLLM` needs no model at all. It answers by quoting the best retrieved passage. It exists
so that the whole pipeline (and the tests) run without a key, and as a "retrieval-only"
baseline for the evaluation. It cannot translate or hold a conversation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import requests


class LLMError(Exception):
    pass


@dataclass
class LLMResult:
    text: str
    model: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class OpenAICompatibleLLM:
    name = "openai_compatible"

    def __init__(self, base_url: str, api_key: str, model: str, temperature: float = 0.3,
                 max_tokens: int = 300, timeout_s: int = 60, retries: int = 1):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key, self.model = api_key, model
        self.temperature, self.max_tokens, self.timeout_s, self.retries = temperature, max_tokens, timeout_s, retries

    def generate(self, messages: list[dict], **overrides) -> LLMResult:
        # `hits` / `lang` are passed for the offline fallback; the API only needs the messages.
        payload = {"model": self.model, "messages": messages,
                   "temperature": overrides.get("temperature", self.temperature),
                   "max_tokens": overrides.get("max_tokens", self.max_tokens)}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last_exc = None
        t0 = time.perf_counter()
        for attempt in range(self.retries + 1):
            try:
                r = requests.post(self.url, json=payload, headers=headers, timeout=self.timeout_s)
                if r.status_code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    time.sleep(1.5 * (attempt + 1))  # simple backoff on rate-limit / server errors
                    continue
                if r.status_code != 200:
                    raise LLMError(f"LLM HTTP {r.status_code}: {r.text[:200]}")
                data = r.json()
                text = (data["choices"][0]["message"]["content"] or "").strip()
                usage = data.get("usage") or {}
                return LLMResult(text, data.get("model", self.model), round((time.perf_counter() - t0) * 1000, 1),
                                 usage.get("prompt_tokens"), usage.get("completion_tokens"))
            except (requests.RequestException, KeyError, ValueError) as exc:
                last_exc = exc
                if attempt < self.retries:
                    time.sleep(1.0)
        raise LLMError(f"LLM request failed: {last_exc}")


class OfflineLLM:
    """Retrieval-only fallback: returns the top passage verbatim, with its citation marker."""

    name = "offline"
    model = "offline-extractive"

    NO_CONTEXT = {
        "en": "I don't have information about that in my knowledge base. A doctor or the Tele-MANAS helpline (14416) can help.",
        "hi": "मेरे ज्ञान-आधार में इसकी जानकारी नहीं है। डॉक्टर या Tele-MANAS हेल्पलाइन (14416) मदद कर सकते हैं।",
    }

    def generate(self, messages: list[dict], hits=None, lang: str = "en", **_) -> LLMResult:
        t0 = time.perf_counter()
        hits = hits or []
        if not hits:
            text = self.NO_CONTEXT[lang]
        else:
            # Prefer a passage already in the reply language (the KB has Hindi summaries).
            same = [h for h in hits if (h.doc_id.endswith("_hi")) == (lang == "hi")]
            best = (same or hits)[0]
            idx = hits.index(best) + 1
            body = best.text
            text = f"{body[:450].rsplit(' ', 1)[0] if len(body) > 450 else body} [{idx}]"
        return LLMResult(text, self.model, round((time.perf_counter() - t0) * 1000, 1))


def make_llm(settings):
    if not settings.llm_enabled:
        return OfflineLLM()
    return OpenAICompatibleLLM(settings.llm_base_url, settings.llm_api_key, settings.llm_model,
                               settings.llm_temperature, settings.llm_max_tokens, settings.llm_timeout_s)
