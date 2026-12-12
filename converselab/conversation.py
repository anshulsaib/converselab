"""Conversation manager: one user message in, one grounded, safe, language-checked reply out.

Per turn:
  1. safety check on the user text (crisis language -> fixed escalation message, no LLM)
  2. retrieval: top-k knowledge-base passages for the user's question
  3. prompt = system instructions + recent history + (passages + question)
  4. LLM generation
  5. output checks: diagnostic claims -> safe fallback; wrong language -> one corrective retry
  6. update history (the question is stored WITHOUT the passages, to keep the context small)
"""
from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field

from .lang import detect_language, language_consistent, reply_language
from .llm import LLMError
from .safety import SAFE_FALLBACK, SAFETY_MESSAGE, contains_crisis_language, flags_diagnosis

log = logging.getLogger(__name__)

LANG_NAME = {"en": "English", "hi": "Hindi (Devanagari script)"}

SYSTEM_PROMPT = """You are ConverseLab, a warm, calm voice assistant that gives general, educational information about mental health and wellbeing.

Rules:
1. Reply ONLY in {language}. Use simple everyday words. Keep the reply to 2-4 short sentences, because it will be read aloud: no lists, no markdown, no emojis.
2. Base every factual statement on the numbered CONTEXT passages and cite them like [1] or [2]. If the context does not cover the question, say you don't have that information and suggest speaking to a doctor or calling Tele-MANAS on 14416. Never invent facts, statistics or phone numbers.
3. You are not a clinician. Never diagnose, never say or imply that the user has a disorder, never recommend, name or dose a medicine for the user, and never discourage professional help.
4. If the user describes ongoing distress, respond with empathy first, then share relevant information and encourage professional support.
5. Use the conversation history to understand follow-up questions such as "how is it treated?"."""


@dataclass
class TurnResult:
    reply: str
    reply_language: str
    detected_language: str
    sources: list
    safety_triggered: bool = False
    diagnosis_blocked: bool = False
    language_ok: bool = True
    language_retry: bool = False
    model: str = ""
    timings_ms: dict = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def build_context(hits) -> str:
    if not hits:
        return "(no relevant passages found)"
    return "\n\n".join(f"[{i}] ({h.title}) {h.text}" for i, h in enumerate(hits, 1))


class ConversationManager:
    def __init__(self, kb, llm, top_k: int = 3, min_score: float = 0.0, event_log=None):
        self.kb, self.llm, self.top_k, self.min_score, self.events = kb, llm, top_k, min_score, event_log

    def _messages(self, session, user_text: str, hits, lang: str, strict_language: bool = False) -> list[dict]:
        system = SYSTEM_PROMPT.format(language=LANG_NAME[lang])
        if strict_language:
            system += f"\n\nIMPORTANT: your previous answer was in the wrong language. Answer ONLY in {LANG_NAME[lang]}."
        user = (f"CONTEXT:\n{build_context(hits)}\n\n"
                f"QUESTION (answer in {LANG_NAME[lang]}): {user_text}")
        return [{"role": "system", "content": system}, *session.messages(), {"role": "user", "content": user}]

    def respond(self, session, user_text: str, language: str | None = None) -> TurnResult:
        t_start = time.perf_counter()
        timings: dict = {}
        user_text = user_text.strip()
        detected = detect_language(user_text)
        lang = reply_language(language or session.language, detected)

        # 1. Safety gate: deterministic, before anything else.
        if contains_crisis_language(user_text):
            session.safety_flagged = True
            reply = SAFETY_MESSAGE[lang]
            session.add("user", user_text, detected)
            session.add("assistant", reply, lang)
            timings["total"] = round((time.perf_counter() - t_start) * 1000, 1)
            self._log(session, "turn", lang, detected, [], timings, safety=True)
            return TurnResult(reply, lang, detected, [], safety_triggered=True, model="safety-template",
                              timings_ms=timings)

        # 2. Retrieval.
        t = time.perf_counter()
        hits = self.kb.search(user_text, k=self.top_k, min_score=self.min_score)
        timings["retrieval"] = round((time.perf_counter() - t) * 1000, 1)

        # 3-4. Generation.
        t = time.perf_counter()
        error = None
        try:
            result = self.llm.generate(self._messages(session, user_text, hits, lang), hits=hits, lang=lang)
            reply, model = result.text, result.model
        except LLMError as exc:
            log.warning("LLM failed: %s", exc)
            error = "llm_unavailable"
            reply = {"en": "Sorry, I couldn't generate an answer just now. Please try again in a moment.",
                     "hi": "माफ़ कीजिए, अभी जवाब नहीं बन पाया। कृपया थोड़ी देर बाद फिर कोशिश करें।"}[lang]
            model = getattr(self.llm, "model", "")
        timings["llm"] = round((time.perf_counter() - t) * 1000, 1)

        # 5. Output checks.
        diagnosis_blocked = False
        if error is None and flags_diagnosis(reply):
            diagnosis_blocked = True
            reply = SAFE_FALLBACK[lang]
        lang_ok = language_consistent(reply, lang)
        retried = False
        if error is None and not lang_ok and not diagnosis_blocked and self.llm.name != "offline":
            retried = True
            t = time.perf_counter()
            try:
                again = self.llm.generate(self._messages(session, user_text, hits, lang, strict_language=True),
                                          hits=hits, lang=lang)
                if language_consistent(again.text, lang) and not flags_diagnosis(again.text):
                    reply, lang_ok = again.text, True
            except LLMError:
                pass
            timings["llm_retry"] = round((time.perf_counter() - t) * 1000, 1)

        # 6. History.
        session.add("user", user_text, detected)
        session.add("assistant", reply, lang)
        timings["total"] = round((time.perf_counter() - t_start) * 1000, 1)
        sources = [h.to_dict() for h in hits]
        self._log(session, "turn", lang, detected, hits, timings, model=model, language_ok=lang_ok,
                  diagnosis_blocked=diagnosis_blocked, error=error, user=user_text, reply=reply)
        return TurnResult(reply, lang, detected, sources, False, diagnosis_blocked, lang_ok, retried, model,
                          timings, error)

    def _log(self, session, event, lang, detected, hits, timings, user=None, reply=None, **fields):
        if self.events is None:
            return
        self.events.write(event, session.id, content={"user": user, "reply": reply},
                          reply_language=lang, detected_language=detected, timings_ms=timings,
                          sources=[h.doc_id for h in hits], **fields)
