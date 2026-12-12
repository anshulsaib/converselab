"""Create the synthetic STT test audio by speaking each sentence of data/stt_eval.csv with TTS.

The audio is synthetic (clean studio-quality TTS voices). It is ideal for a reproducible,
licence-free regression test, but WER on TTS audio is an OPTIMISTIC lower bound: real users
have accents, noise, hesitations and cheaper microphones. Record yourself for a second set.

Usage:
  python -m evaluation.make_synthetic_audio --engine edge   # online, neural voices (MP3)
  python -m evaluation.make_synthetic_audio --engine say    # macOS offline voices (WAV)
"""
from __future__ import annotations

import argparse
import asyncio
import csv

from evaluation.common import AUDIO_DIR, DATA_DIR, ErrorLog


async def main_async(engine: str) -> None:
    from converselab.config import get_settings
    from converselab.tts import make_tts

    settings = get_settings()
    settings.tts_engine = engine
    tts = make_tts(settings)
    ext = ".mp3" if tts.mime == "audio/mpeg" else ".wav"
    out_dir = AUDIO_DIR / engine
    out_dir.mkdir(parents=True, exist_ok=True)
    errors = ErrorLog(f"make_audio_{engine}")
    rows = list(csv.DictReader((DATA_DIR / "stt_eval.csv").open(encoding="utf-8")))
    for r in rows:
        try:
            audio = await tts.synthesize(r["text"], r["language"])
            (out_dir / f"{r['id']}{ext}").write_bytes(audio)
            print(f"ok   {r['id']}")
        except Exception as exc:  # noqa: BLE001
            errors.add(r["id"], exc)
            print(f"FAIL {r['id']}: {exc}")
    print(f"{len(rows) - errors.count}/{len(rows)} files written to {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["edge", "say"], default="edge")
    asyncio.run(main_async(ap.parse_args().engine))


if __name__ == "__main__":
    main()
