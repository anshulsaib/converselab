# ConverseLab on your CV: add only after it runs on your Mac

**Rule.** Add the bullet only after `python scripts/smoke_test.py` passes, you have held at least one full Hindi voice conversation in the browser, and `make eval` has produced numbers. Then fill the brackets with **your measured values** from `evaluation/RESULTS.md`. If something didn't work, leave that claim out.

## Personal Project entry (2 lines)

**ConverseLab – Hindi–English Voice Assistant (prototype)** | Python, FastAPI, faster-whisper, RAG, edge-tts
- Built an end-to-end cascaded voice agent (Whisper STT → multilingual-E5 RAG over cited WHO/MoHFW sources → LLM via OpenAI-compatible API → neural TTS) with a FastAPI backend, browser recording, session memory and a crisis-language safety gate; evaluated WER [x.xx], Recall@1 [x.xx] and end-to-end latency p50 [x.x s] on synthetic Hindi/English test sets.

## If space is tight (1 line)

- ConverseLab: Hindi–English voice assistant (Whisper STT, multilingual RAG, LLM, TTS; FastAPI), with WER, retrieval and latency evaluation.

## Skills you can then list (each is genuinely used in the code)

`faster-whisper / Whisper`, `speech-to-text`, `text-to-speech`, `RAG`, `sentence embeddings (multilingual-E5)`, `vector search`, `prompt engineering`, `OpenAI-compatible LLM APIs`, `WER/CER`, `Recall@k/MRR`, `pytest`.

Do **not** list LangChain, vector databases (FAISS/Chroma) or a cloud platform. ConverseLab deliberately doesn't use them, and an interviewer may ask.

## Interview framing (30 seconds)

"After seeing the Converse-AI advert I built a small version of the pipeline it describes, to learn the speech and RAG parts I hadn't used at Railbit. It's a cascaded agent: Whisper for Hindi and English speech, retrieval over WHO and Tele-MANAS material with multilingual embeddings, an LLM that has to cite what it retrieved, and TTS. A safety gate handles crisis language before the LLM sees it. The part I'm proudest of is the evaluation. For example, I measured that a lexical retriever finds the right English document for only 11% of Hindi questions, which is why I use multilingual embeddings. It's a technical prototype, not clinically validated, and I'm clear about that."
