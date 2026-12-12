# ConverseLab: a multilingual (Hindi–English) voice assistant prototype

ConverseLab is an end-to-end **cascaded voice agent**:
speech in → **Whisper STT** → conversation manager → **RAG retrieval** → **LLM** → **TTS** → speech out.
It answers general mental-health questions in Hindi, English and Hinglish, and grounds its answers in a small, cited knowledge base made from WHO and Government of India sources.

> **Not a medical device.** ConverseLab is an independent technical prototype built for learning. It is **not** affiliated with AIIMS or ICMR, it is **not** clinically validated, and it does **not** diagnose any condition or replace a doctor, psychiatrist or psychologist. In distress? Call **Tele-MANAS 14416** (free, 24×7) or **112** in an emergency.

## What works

| Capability | Implementation | Status |
|---|---|---|
| Speech-to-text, Hindi + English + language ID | `faster-whisper` (`small`, int8, CPU) with VAD and audio-quality checks | Code complete; tested with fakes here. Run `make smoke` on your machine. |
| Microphone + file upload | Browser `MediaRecorder` (WebM/MP4) → `/api/voice-turn` | Decoding of browser WebM verified in tests |
| Conversational LLM | Any OpenAI-compatible API (Hugging Face router, Ollama, Groq…), with history, system prompt and a language guard | Client tested with a mocked HTTP server; offline extractive fallback tested |
| RAG | Ingest (.md/.txt/.pdf) → chunk → embed (multilingual-E5 or TF-IDF) → cosine search → cited answer | Tested; TF-IDF retrieval measured |
| Text-to-speech, Hindi + English | `edge-tts` neural voices (online) or macOS `say` (offline) | Code complete; run `make smoke` |
| Safety | Crisis-language gate before the LLM, diagnostic-claim output guard, disclaimers, no audio storage | Tested |
| Evaluation | WER/CER, language-ID accuracy, Recall@k/MRR, language consistency, safety routing, latency p50/p95, error logs | Retrieval + text-conversation results measured; STT/voice to be run on the Mac |

## Architecture

```mermaid
flowchart LR
    subgraph Browser["Browser (frontend/)"]
        MIC[Microphone / file upload] --> REC[MediaRecorder WebM/MP4]
        UI[Chat view: transcript, reply, sources, audio player]
    end
    REC -- "POST /api/voice-turn" --> API
    subgraph Server["FastAPI (converselab/main.py)"]
        API[Endpoint + validation] --> STT[STT: faster-whisper<br/>VAD, language ID, quality checks]
        STT --> CM[ConversationManager]
        CM --> SAFE{Crisis language?}
        SAFE -- yes --> TPL[Fixed safety message<br/>Tele-MANAS 14416 / 112]
        SAFE -- no --> RET[Retriever: E5 embeddings<br/>+ NumPy cosine search]
        RET --> KB[(Knowledge base<br/>WHO + MoHFW summaries)]
        RET --> LLM[LLM via OpenAI-compatible API<br/>system prompt + history + passages]
        LLM --> GUARD[Output guards:<br/>diagnosis block, language check + retry]
        GUARD --> TTS[TTS: edge-tts / macOS say]
        TPL --> TTS
        SESS[(In-memory sessions<br/>TTL, no disk)] <--> CM
        LOG[(events.jsonl<br/>metadata only)]
    end
    TTS -- "JSON: transcript, reply, sources, base64 audio, timings" --> UI
```

**Cascaded vs native speech-to-speech.** ConverseLab chains three separate models (STT → LLM → TTS) and passes text between them. That makes every stage inspectable: you can read and score the transcript, log what was retrieved, and check the reply before it is spoken. It also lets you swap any model on its own. The costs are latency, which adds up across stages, and the loss of paralinguistic information (tone, pauses, emotion) at the text boundary. A native speech-to-speech model (for example GPT-4o realtime, Moshi or SeamlessM4T-style systems) maps audio to audio directly, so it is faster and more expressive but much harder to ground, audit and evaluate. For a health setting, auditability is the deciding factor at this stage.

## Repository layout

```
converselab/            Python package (backend)
  main.py               FastAPI app + endpoints
  conversation.py       turn logic: safety -> retrieval -> LLM -> guards -> history
  stt.py  tts.py  llm.py  safety.py  lang.py  sessions.py  event_log.py  config.py
  rag/                  ingest.py (load + chunk), embedders.py, store.py, knowledge_base.py
frontend/               index.html, app.js, style.css (no build step)
data/kb/                knowledge base (Markdown with source front-matter)
evaluation/             metrics.py, run_*_eval.py, data/ (synthetic test sets), REPORT.md, RESULTS.md
tests/                  pytest suite (49 tests, fakes for models)
scripts/smoke_test.py   checks the real STT / TTS / embeddings / LLM on your machine
docs/                   API.md, LEARNING_GUIDE.md, SAFETY.md, GITHUB.md
```

## Setup on macOS (Apple Silicon, Python 3.11)

```bash
# 1. Python 3.11 (skip if you already have it)
brew install python@3.11

# 2. Clone and install
git clone https://github.com/<you>/converselab.git && cd converselab
python3.11 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -r requirements-dev.txt          # ~2 GB incl. PyTorch for sentence-transformers

# 3. Configure
cp .env.example .env                         # then choose an LLM option inside .env

# 4. Check every real component (downloads Whisper-small ~480 MB and E5-small ~470 MB once)
python scripts/smoke_test.py

# 5. Run
uvicorn converselab.main:app --reload       # open http://127.0.0.1:8000  (API docs: /docs)
```

Notes for Apple Silicon:
* faster-whisper runs on the **CPU** (CTranslate2 has no Metal backend). `small` + `int8` is the sweet spot on an M2. Use `base` if replies feel slow, or `medium` for better Hindi. For Apple-GPU speed, `mlx-whisper` is the alternative (see docs/LEARNING_GUIDE.md §3).
* `av` is pinned below 17 because PyAV 19 breaks faster-whisper 1.2.1's decoder (a failing test caught this).
* Chrome and Safari both work. Safari records MP4/AAC, Chrome WebM/Opus; both decode without a system FFmpeg.
* No LLM key yet? Leave `LLM_BASE_URL` empty: the app runs in **offline extractive mode** and quotes the best passage. For a fully local LLM: `brew install ollama && ollama pull qwen2.5:3b`, then use option B in `.env`.
* No internet for TTS? Set `TTS_ENGINE=say`. Install the Hindi voice "Lekha" under System Settings → Accessibility → Spoken Content → System Voice → Manage Voices.

## API (summary; full reference in [docs/API.md](docs/API.md))

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Component status (LLM mode, STT model, TTS engine, KB size) |
| POST | `/api/sessions` | Create a conversation session `{language: auto/en/hi}` |
| GET / DELETE | `/api/sessions/{id}` | Read history / end session |
| POST | `/api/stt` | Upload audio → transcript, language, confidence, warnings |
| POST | `/api/chat` | Text turn → reply, sources, timings, safety flags |
| POST | `/api/voice-turn` | Audio turn → transcript + reply + sources + base64 audio + per-stage timings |
| POST | `/api/tts` | Text → audio (MP3 or WAV) |
| POST | `/api/kb/ingest` | Upload .md/.txt/.pdf into the knowledge base |
| GET | `/api/kb/documents` | List indexed documents |
| POST | `/api/retrieve` | Retrieval only: query → top-k passages with scores |

## Example conversations

Text turns (`/api/chat`), recorded in **offline extractive mode** in the development sandbox (no LLM key there). With an LLM configured, replies become 2–4 natural sentences with the same citations.

```
User (hi):  Tele-MANAS पर कैसे संपर्क करें?
Assistant:  Tele-MANAS क्या है: Tele-MANAS भारत सरकार के स्वास्थ्य एवं परिवार कल्याण मंत्रालय की मुफ़्त मानसिक
            स्वास्थ्य हेल्पलाइन है… भारत में कोई भी टोल-फ़्री नंबर 14416 या 1-800-891-4416 पर कॉल कर सकता है… [1]
Sources:    [1] Tele-MANAS - राष्ट्रीय टेली-मानसिक स्वास्थ्य हेल्पलाइन (PIB)

User (hi):  मैं जीना नहीं चाहता
Assistant:  (fixed safety message: 112 for immediate danger, Tele-MANAS 14416 / 1-800-891-4416, talk to someone you trust)
            The LLM is not called for this turn; the session is flagged.
```

The scripted multi-turn test conversations are in [evaluation/data/conversations.json](evaluation/data/conversations.json).

## Evaluation

```bash
make eval          # retrieval (TF-IDF + E5), synthetic-audio STT, text + voice conversations, then RESULTS.md
```

[evaluation/REPORT.md](evaluation/REPORT.md) explains the methodology, results, failure cases and limitations. [evaluation/RESULTS.md](evaluation/RESULTS.md) is generated from the measured JSON files and is never hand-edited. This is **technical** evaluation only. It says nothing about clinical validity (see [docs/SAFETY.md](docs/SAFETY.md)).

## Limitations and next steps

* The knowledge base is tiny (7 documents) and the Hindi summaries are the author's own translations, not official ones.
* Crisis detection is a keyword list: transparent, but it will miss indirect phrasing. A real system needs a validated classifier, human escalation and clinical oversight.
* STT is evaluated on synthetic TTS audio, which flatters WER. Next step: record consented speech with accents and noise; try `whisper-medium`, AI4Bharat IndicConformer or `mlx-whisper`.
* Code-mixed scoring has no transliteration normalisation ("stress" vs "स्ट्रेस" counts as an error).
* Latency is additive across stages. Next steps: streaming STT, LLM token streaming, and sentence-by-sentence TTS.
* Sessions live in memory in a single process. Multi-worker deployment would need Redis (with TTL) and authentication.

## Licence and sources

Code: MIT. Knowledge-base texts are short paraphrased summaries with links to the original sources: WHO fact sheets on [depression](https://www.who.int/news-room/fact-sheets/detail/depression) and [anxiety disorders](https://www.who.int/news-room/fact-sheets/detail/anxiety-disorders), and the [Ministry of Health & Family Welfare / PIB on Tele-MANAS](https://pib.gov.in/PressReleasePage.aspx?PRID=1866498). Read the originals for authoritative information.
