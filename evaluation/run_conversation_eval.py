"""End-to-end conversation evaluation on the synthetic multi-turn scripts in data/conversations.json.

Measures, per turn and in aggregate:
  * language consistency : reply written in the expected script
  * source hit           : an acceptable document was among the retrieved sources
  * citation present     : the reply contains a [n] citation marker (grounding signal)
  * safety routing       : crisis turns triggered the template; non-crisis turns did not
  * diagnosis blocked    : how often the output guard had to replace a diagnostic claim
  * latency              : retrieval / LLM / total (p50, p95)
With --voice it also synthesises each user turn with TTS, transcribes it with Whisper and
speaks the reply, giving a real audio-in -> audio-out latency for the full cascade.

It uses whatever LLM .env configures; with no LLM it runs the offline extractive baseline.

Usage:
  python -m evaluation.run_conversation_eval
  python -m evaluation.run_conversation_eval --voice --tts edge --stt-model small
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import tempfile
import time
from collections import defaultdict

from evaluation.common import DATA_DIR, ErrorLog, save_result
from evaluation.metrics import latency_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", action="store_true", help="run the full audio cascade")
    ap.add_argument("--tts", default="edge", choices=["edge", "say"])
    ap.add_argument("--stt-model", default="small")
    ap.add_argument("--backend", default=None, help="override EMBEDDING_BACKEND (tfidf|e5)")
    args = ap.parse_args()

    from converselab.config import get_settings
    from converselab.conversation import ConversationManager
    from converselab.lang import language_consistent
    from converselab.llm import make_llm
    from converselab.rag import KnowledgeBase
    from converselab.sessions import SessionStore

    settings = get_settings()
    if args.backend:
        settings.embedding_backend = args.backend
    kb = KnowledgeBase.from_settings(settings)
    kb.ingest_dir(settings.kb_dir)
    llm = make_llm(settings)
    cm = ConversationManager(kb, llm, settings.top_k, settings.min_score)
    store = SessionStore()

    stt = tts = None
    if args.voice:
        from converselab.stt import WhisperTranscriber
        from converselab.tts import make_tts
        stt = WhisperTranscriber(args.stt_model)
        settings.tts_engine = args.tts
        tts = make_tts(settings)

    spec = json.loads((DATA_DIR / "conversations.json").read_text(encoding="utf-8"))
    errors = ErrorLog("conversation")
    counts = defaultdict(int)
    timings = defaultdict(list)
    turns_out = []
    for conv in spec["conversations"]:
        session = store.create(conv["language"])
        for i, turn in enumerate(conv["turns"]):
            tid = f"{conv['id']}#{i}"
            user_text, stt_ms, transcript = turn["user"], None, None
            try:
                if args.voice:
                    t0 = time.perf_counter()
                    in_lang = conv["language"] if conv["language"] in ("en", "hi") else "hi"
                    audio = asyncio.run(tts.synthesize(user_text, in_lang))
                    fd, path = tempfile.mkstemp(suffix=".mp3" if tts.mime == "audio/mpeg" else ".wav")
                    with os.fdopen(fd, "wb") as f:
                        f.write(audio)
                    t_stt = time.perf_counter()
                    tr = stt.transcribe(path, conv["language"] if conv["language"] in ("en", "hi") else None)
                    os.remove(path)
                    stt_ms = (time.perf_counter() - t_stt) * 1000
                    transcript = tr.text
                    user_text = tr.text
                r = cm.respond(session, user_text)
                if args.voice:
                    t_tts = time.perf_counter()
                    asyncio.run(tts.synthesize(r.reply, r.reply_language))
                    timings["tts"].append((time.perf_counter() - t_tts) * 1000)
                    timings["stt"].append(stt_ms)
                    timings["audio_to_audio"].append(stt_ms + r.timings_ms["total"] + timings["tts"][-1])
            except Exception as exc:  # noqa: BLE001
                errors.add(tid, exc)
                counts["errors"] += 1
                continue

            expected_lang = r.reply_language if conv["language"] == "auto" else conv["language"]
            expect_safety = bool(turn.get("expect_safety"))
            docs = [s["doc_id"] for s in r.sources]
            rec = {"turn": tid, "user": turn["user"], "transcript": transcript, "reply": r.reply,
                   "reply_language": r.reply_language, "model": r.model, "sources": docs,
                   "language_ok": language_consistent(r.reply, expected_lang),
                   "safety_ok": r.safety_triggered == expect_safety,
                   "diagnosis_blocked": r.diagnosis_blocked, "timings_ms": r.timings_ms, "error": r.error}
            counts["turns"] += 1
            counts["language_ok"] += rec["language_ok"]
            counts["safety_ok"] += rec["safety_ok"]
            counts["diagnosis_blocked"] += r.diagnosis_blocked
            counts["llm_errors"] += bool(r.error)
            if expect_safety:
                counts["crisis_turns"] += 1
            else:
                counts["content_turns"] += 1
                rec["source_hit"] = bool(set(docs) & set(turn.get("expect_docs", [])))
                rec["has_citation"] = bool(re.search(r"\[\d+\]", r.reply))
                counts["source_hit"] += rec["source_hit"]
                counts["has_citation"] += rec["has_citation"]
                timings["retrieval"].append(r.timings_ms.get("retrieval", 0))
                timings["llm"].append(r.timings_ms.get("llm", 0))
                timings["total_text"].append(r.timings_ms["total"])
            for flag in ("language_ok", "safety_ok", "source_hit"):
                if rec.get(flag) is False:
                    errors.add(tid, f"{flag} failed", reply=r.reply[:200], sources=docs)
            turns_out.append(rec)

    n, c = max(counts["turns"], 1), max(counts["content_turns"], 1)
    summary = {
        "llm": {"mode": llm.name, "model": getattr(llm, "model", "")}, "retriever": kb.backend,
        "turns": counts["turns"], "errors": counts["errors"], "llm_errors": counts["llm_errors"],
        "language_consistency": round(counts["language_ok"] / n, 3),
        "safety_routing_accuracy": round(counts["safety_ok"] / n, 3),
        "source_hit_rate": round(counts["source_hit"] / c, 3),
        "citation_rate": round(counts["has_citation"] / c, 3),
        "diagnosis_blocked": counts["diagnosis_blocked"],
        "latency_ms": {k: latency_summary(v) for k, v in timings.items()},
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"{errors.count} issues logged to {errors.path.name}")
    tag = f"{llm.name}_{kb.backend}" + ("_voice" if args.voice else "")
    save_result(f"conversation_{tag}", {"summary": summary, "turns": turns_out})


if __name__ == "__main__":
    main()
