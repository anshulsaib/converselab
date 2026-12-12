"""Check every REAL component on your machine, one by one, and print PASS / FAIL / SKIP.

Run this first after installing:   python scripts/smoke_test.py
It downloads the Whisper and E5 models on first use (~0.5 GB in total for 'small' + e5-small).
"""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from converselab.config import get_settings  # noqa: E402

results = []


def report(name, status, detail=""):
    results.append((name, status))
    print(f"[{status:4s}] {name}: {detail}")


def main():
    s = get_settings()

    # 1. TTS (also produces the audio used to test STT)
    audio_files = {}
    try:
        from converselab.tts import make_tts
        tts = make_tts(s)
        for lang, text in {"en": "How can I sleep better at night?", "hi": "मुझे रात को नींद नहीं आती।"}.items():
            t = time.perf_counter()
            audio = asyncio.run(tts.synthesize(text, lang))
            fd, path = tempfile.mkstemp(suffix=".mp3" if tts.mime == "audio/mpeg" else ".wav")
            os.write(fd, audio)
            os.close(fd)
            audio_files[lang] = (path, text)
            report(f"TTS {s.tts_engine} {lang}", "PASS", f"{len(audio)} bytes in {time.perf_counter() - t:.2f}s")
    except Exception as exc:  # noqa: BLE001
        report(f"TTS {s.tts_engine}", "FAIL", repr(exc))

    # 2. STT
    if audio_files:
        try:
            from converselab.stt import WhisperTranscriber
            from evaluation.metrics import wer
            stt = WhisperTranscriber(s.stt_model, s.stt_device, s.stt_compute_type)
            t = time.perf_counter()
            stt._load()
            report(f"STT load whisper-{s.stt_model}", "PASS", f"{time.perf_counter() - t:.1f}s")
            for lang, (path, ref) in audio_files.items():
                t = time.perf_counter()
                tr = stt.transcribe(path, None)
                report(f"STT {lang} (auto language)", "PASS",
                       f"'{tr.text}' lang={tr.language} p={tr.language_probability} WER={wer(ref, tr.text):.2f} "
                       f"in {time.perf_counter() - t:.2f}s")
        except Exception as exc:  # noqa: BLE001
            report("STT", "FAIL", repr(exc))
        finally:
            for path, _ in audio_files.values():
                os.remove(path)
    else:
        report("STT", "SKIP", "no TTS audio to transcribe; try STT with your own file via the web UI")

    # 3. Embeddings / retrieval
    try:
        from converselab.rag import KnowledgeBase
        t = time.perf_counter()
        kb = KnowledgeBase.from_settings(s)
        n = kb.ingest_dir(s.kb_dir)
        hits = kb.search("डिप्रेशन का इलाज क्या है?", k=1)
        report(f"RAG {kb.backend}", "PASS", f"{n} chunks, top hit for Hindi query: {hits[0].doc_id} "
                                            f"({hits[0].score}) in {time.perf_counter() - t:.1f}s")
    except Exception as exc:  # noqa: BLE001
        report(f"RAG {s.embedding_backend}", "FAIL", repr(exc))

    # 4. LLM
    if not s.llm_enabled:
        report("LLM", "SKIP", "LLM_BASE_URL not set: the app will run in offline extractive mode")
    else:
        try:
            from converselab.llm import make_llm
            r = make_llm(s).generate([{"role": "user", "content": "Reply with one short Hindi sentence: नमस्ते"}],
                                     max_tokens=40)
            report(f"LLM {s.llm_model}", "PASS", f"'{r.text[:80]}' in {r.latency_ms:.0f} ms")
        except Exception as exc:  # noqa: BLE001
            report(f"LLM {s.llm_model}", "FAIL", repr(exc))

    failed = [n for n, st in results if st == "FAIL"]
    print("\nAll components OK." if not failed else f"\nFailed: {', '.join(failed)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
