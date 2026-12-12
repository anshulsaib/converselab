# Publishing on GitHub

## Repository description (about 350 characters)

> Hindi–English voice assistant prototype: faster-whisper STT → multilingual-E5 RAG over WHO/MoHFW sources → LLM (any OpenAI-compatible API) → edge-tts / macOS TTS. FastAPI + vanilla JS, safety gate for crisis language, WER/CER, Recall@k and latency evaluation. Educational prototype, not a diagnostic tool.

**Topics:** `speech-recognition` `whisper` `faster-whisper` `rag` `retrieval-augmented-generation` `llm` `hindi` `multilingual` `text-to-speech` `fastapi` `voice-assistant` `conversational-ai` `nlp` `responsible-ai`

## Before the first push

```bash
git init && git branch -M main
cat .gitignore                    # .env, logs/, audio and the index must be ignored
git status                        # make sure .env is NOT listed
```

## Suggested commit sequence

Commit each step only after you have run it yourself on your Mac. Then the history matches what you actually built and tested, and you can explain every step.

1. `chore: project skeleton, config from environment, .env.example, .gitignore, licence`
2. `feat(lang): language detection (en / hi / Hinglish), normalisation, script-consistency check`
3. `feat(rag): document ingestion with source front-matter and paragraph-aware chunking`
4. `feat(rag): E5 and TF-IDF embedders, NumPy vector store, knowledge base`
5. `docs(kb): WHO and MoHFW summaries in English and Hindi with source links`
6. `feat(safety): crisis-language gate and diagnostic-claim output guard`
7. `feat(llm): OpenAI-compatible client with retries, plus offline extractive fallback`
8. `feat(conversation): turn manager with history window, grounding prompt, language retry`
9. `feat(stt): faster-whisper transcriber with VAD, language ID and audio-quality checks`
10. `feat(tts): edge-tts and macOS say engines`
11. `feat(api): FastAPI endpoints for sessions, stt, chat, voice-turn, tts, kb, retrieve`
12. `feat(ui): browser recorder, chat view with sources, audio playback`
13. `test: 49 pytest tests with fakes; mocked LLM HTTP; WebM decoding`
14. `fix(deps): pin av<17; PyAV 19 breaks faster-whisper decoding`
15. `feat(eval): WER/CER, Recall@k/MRR, conversation and latency evaluation scripts`
16. `docs: README with architecture, API reference, safety notes, evaluation report`
17. `eval: add measured results from M2 run` (only after you run `make eval`)

## README badge ideas (optional)

`![tests](https://img.shields.io/badge/tests-49%20passing-brightgreen)`. Update the number if it changes. Better still, add a GitHub Actions workflow that runs `pytest`, because the suite needs no model downloads.
