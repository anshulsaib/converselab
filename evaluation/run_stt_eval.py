"""STT evaluation: corpus WER and CER per category, language-identification accuracy, and speed.

Runs Whisper twice per clip:
  * forced language (the language the clip is labelled with) -> WER/CER
  * auto language detection -> was the language identified correctly?

Real-time factor (RTF) = processing time / audio duration; RTF < 1 means faster than real time.

Usage (after make_synthetic_audio):
  python -m evaluation.run_stt_eval --audio-dir evaluation/data/audio/edge --model small
"""
from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

from evaluation.common import AUDIO_DIR, DATA_DIR, ErrorLog, save_result
from evaluation.metrics import cer, corpus_cer, corpus_wer, latency_summary, wer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", default=str(AUDIO_DIR / "edge"))
    ap.add_argument("--model", default="small")
    ap.add_argument("--compute-type", default="int8")
    args = ap.parse_args()

    from converselab.stt import WhisperTranscriber

    stt = WhisperTranscriber(args.model, "cpu", args.compute_type)
    t0 = time.perf_counter()
    stt._load()
    load_s = time.perf_counter() - t0

    audio_dir = Path(args.audio_dir)
    rows = list(csv.DictReader((DATA_DIR / "stt_eval.csv").open(encoding="utf-8")))
    errors = ErrorLog(f"stt_{args.model}")
    by_cat = defaultdict(list)
    lid = defaultdict(list)
    rtf, lat, items = [], [], []
    for r in rows:
        files = list(audio_dir.glob(f"{r['id']}.*"))
        if not files:
            errors.add(r["id"], "audio file missing")
            continue
        path = str(files[0])
        try:
            t = time.perf_counter()
            forced = stt.transcribe(path, language=r["language"])
            elapsed = time.perf_counter() - t
            auto = stt.transcribe(path, language=None)
        except Exception as exc:  # noqa: BLE001
            errors.add(r["id"], exc)
            continue
        lat.append(elapsed * 1000)
        rtf.append(elapsed / forced.duration_s)
        by_cat[r["category"]].append((r["text"], forced.text))
        lid[r["category"]].append(auto.language == r["language"])
        item = {"id": r["id"], "category": r["category"], "reference": r["text"], "hypothesis": forced.text,
                "wer": round(wer(r["text"], forced.text), 3), "cer": round(cer(r["text"], forced.text), 3),
                "auto_language": auto.language, "auto_language_prob": auto.language_probability,
                "duration_s": forced.duration_s, "latency_ms": round(elapsed * 1000, 1)}
        items.append(item)
        if item["wer"] > 0:
            errors.add(r["id"], "transcription differs", reference=r["text"], hypothesis=forced.text, wer=item["wer"])

    summary = {}
    for cat, pairs in by_cat.items():
        summary[cat] = {"n": len(pairs), "wer": round(corpus_wer(pairs), 3), "cer": round(corpus_cer(pairs), 3),
                        "lid_accuracy": round(sum(lid[cat]) / len(lid[cat]), 3)}
    all_pairs = [p for ps in by_cat.values() for p in ps]
    if all_pairs:
        summary["all"] = {"n": len(all_pairs), "wer": round(corpus_wer(all_pairs), 3),
                          "cer": round(corpus_cer(all_pairs), 3),
                          "lid_accuracy": round(sum(sum(v) for v in lid.values()) / len(all_pairs), 3)}
    speed = {"model_load_s": round(load_s, 2), "latency_ms": latency_summary(lat),
             "rtf_mean": round(sum(rtf) / len(rtf), 3) if rtf else None}
    for cat, s in summary.items():
        print(f"{cat:11s} n={s['n']:2d}  WER={s['wer']:.3f}  CER={s['cer']:.3f}  LID acc={s['lid_accuracy']:.3f}")
    print("speed:", speed)
    print(f"{errors.count} items with errors or differences logged to {errors.path.name}")
    save_result(f"stt_{args.model}_{audio_dir.name}", {"model": args.model, "compute_type": args.compute_type,
                                                         "audio_dir": audio_dir.name, "summary": summary,
                                                         "speed": speed, "items": items})


if __name__ == "__main__":
    main()
