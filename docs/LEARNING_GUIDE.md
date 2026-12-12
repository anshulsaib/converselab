# ConverseLab learning guide: understand it well enough to defend it

How to use this guide: read a section, then open the file it points to and find each idea in the code. Each section follows the same pattern: **what → why → how it works inside → where it is in the code → alternatives → trade-offs → interview questions**. Say the model answers out loud in your own words. Don't memorise them.

---

## 1. Overall system architecture

**What.** A *cascaded* voice agent with five stages: audio → speech-to-text (STT) → conversation manager (safety, retrieval, prompt) → LLM → text-to-speech (TTS) → audio.

**Why cascaded.** Each stage produces text you can inspect, log, score and swap. In health research that auditability matters more than speed.

**Request walk-through (`POST /api/voice-turn`, `converselab/main.py`):**
1. `_save_upload` checks the file extension and size, then writes a temporary file.
2. `stt.transcribe` runs in a thread pool (Whisper is CPU-bound and blocking). The temp file is deleted in `finally`.
3. `ConversationManager.respond` (`conversation.py`) runs the safety gate, then retrieval, prompt building, the LLM call, output guards, and the history update.
4. `tts.synthesize` turns the reply into speech; the audio goes back as base64 in the JSON response.
5. Every stage is timed into `timings_ms`, and a metadata-only event is logged.

**Design principles you can name:** dependency injection (`create_app(kb=…, llm=…, stt=…, tts=…)`, which is why tests run with fakes); graceful degradation (no LLM key → offline mode; no TTS → text only; TTS failure → text still returned); configuration from the environment (12-factor); privacy by default.

**Interview questions**
- *Why not one end-to-end speech-to-speech model?* "Speech-to-speech models are faster and keep tone of voice, but the intermediate text is hidden. In a mental-health context I need to see and log what the user said, ground the answer in approved sources, and block unsafe output before it's spoken. The cascade gives me those control points, and I can upgrade each model on its own. The cost is latency, which I'd reduce with streaming."
- *What is the single point of failure?* "STT. If the transcript is wrong, everything downstream is wrong. That's why I return confidence warnings to the UI and show the transcript, so the user can see what was heard."

---

## 2. STT / ASR fundamentals

**What.** Automatic speech recognition maps an audio waveform to text.

**How it works.** Raw audio is turned into a time–frequency representation (a *log-Mel spectrogram*: short overlapping windows, an FFT, energies pooled into Mel-scaled bands that mimic human hearing, then a log). A neural network maps that sequence to text tokens. Older systems combined separate acoustic, pronunciation and language models (HMM–GMM, then hybrid DNN–HMM). Modern ones are end-to-end: CTC models (wav2vec2, IndicConformer), RNN-Transducers (streaming on phones), and attention encoder–decoders (Whisper).

**Key concepts.** *CTC* outputs one label per frame plus a "blank" and collapses repeats; it is fast and streams well. *Encoder–decoder* models generate text autoregressively, like a translation model; they handle context well but can *hallucinate* text, especially on silence. *VAD* (voice activity detection) removes silence before recognition.

**Interview questions**
- *Why does Whisper sometimes output text on silence?* "Its decoder is a language model. Given no evidence, it can still produce fluent text it saw often in training, like 'Thank you for watching'. I enable the Silero VAD filter, decode at temperature 0, disable conditioning on previous text, and flag high `no_speech_prob`."
- *CTC vs encoder–decoder?* "CTC assumes outputs are conditionally independent per frame, so it's fast and streams naturally but needs an external language model for context. An encoder–decoder conditions each token on the previous ones, so it's more accurate and multilingual, but slower and it can hallucinate."

---

## 3. Whisper architecture and inference

**Architecture.** A Transformer encoder–decoder trained by OpenAI on hundreds of thousands of hours of weakly supervised, multilingual web audio (680k hours for the original release; more for v3).
- Input: audio resampled to **16 kHz**, padded or cut to **30-second windows**, turned into an 80-bin log-Mel spectrogram (128 bins for large-v3) with 25 ms windows and a 10 ms hop. That gives 3,000 frames.
- Two 1-D convolution layers (the second with stride 2) halve this to 1,500 positions, which then go into the Transformer encoder.
- The decoder is prompted with special tokens: `<|startoftranscript|>`, then a **language token** (`<|hi|>`), a **task token** (`<|transcribe|>` or `<|translate|>`), and optionally `<|notimestamps|>`.
- **Language identification** is a by-product: after `<|startoftranscript|>`, the decoder's probability distribution over language tokens *is* the language-ID result. That is what `language_probability` reports.
- Sizes: tiny 39M, base 74M, small 244M, medium 769M, large ~1.55B parameters; large-v3-turbo shrinks the decoder to 4 layers (~809M) for speed.

**Inference controls (`stt.py`).** `beam_size=5` (beam search keeps the 5 best partial transcripts); `temperature=0.0` (deterministic); `vad_filter=True`; `condition_on_previous_text=False` (stops one error spreading into the next window); and the `language` argument forces the language token (skipping detection).

**faster-whisper.** The same weights, re-implemented on CTranslate2, a C++ inference engine for Transformers with **int8 quantisation** (weights stored as 8-bit integers). Much less memory, much faster on CPU, near-identical accuracy. The model is lazy-loaded once behind a lock (`_load`).

**Alternatives.** openai-whisper (reference PyTorch, slower); **mlx-whisper** (Apple's MLX, uses the M2 GPU, Mac-only); whisper.cpp (C/C++, Metal support); **AI4Bharat IndicConformer** (CTC/RNNT trained on Indian languages, often better Hindi WER, heavier setup); cloud ASR (Google, Azure, Sarvam: good quality, but audio leaves the device).

**Interview questions**
- *Why `small` and int8?* "On an M2 CPU, small/int8 transcribes a few seconds of speech in roughly a second, which suits a conversation. Medium is more accurate for Hindi but about three times slower. It's one environment variable, and my STT evaluation script measures exactly this trade-off as WER against real-time factor."
- *How do you handle Hinglish?* "Whisper has no 'Hinglish' token. If I force `hi`, it tends to write Devanagari, sometimes transliterating English words. In auto mode it may even label code-mixed speech as Urdu, so I flag unexpected language codes. For Hindi users I recommend selecting Hindi rather than auto. Properly, you would fine-tune on code-mixed data, or use an Indic model."
- *What is the 30-second window problem?* "Whisper always sees 30 s windows. Short clips are padded, which wastes compute; long audio is processed window by window, and errors can carry over between windows. VAD and disabling previous-text conditioning reduce both problems."

---

## 4. Audio: sampling, waveform, sample rate, formats

- **Waveform**: air-pressure amplitude over time, stored as a sequence of numbers (samples).
- **Sample rate**: samples per second. By the **Nyquist theorem**, you can only capture frequencies up to half the sample rate. Speech intelligibility lives mostly below 8 kHz, so **16 kHz** is enough for ASR. That is why Whisper resamples everything to 16 kHz. Music uses 44.1 or 48 kHz.
- **Bit depth**: resolution of each sample (16-bit PCM = 65,536 levels). **Channels**: ASR uses mono.
- **Container vs codec**: WAV is a container usually holding uncompressed PCM. WebM (a container) holds **Opus** (a codec): Chrome's MediaRecorder default. MP4/M4A holds **AAC**: what Safari records. MP3 is a lossy codec. Lossy codecs throw away information humans don't hear, and modern codecs at speech bitrates barely affect ASR.
- **In the code**: the browser records WebM or MP4 (`pickMime` in `app.js`); faster-whisper decodes it with PyAV (bundled FFmpeg libraries) and resamples to 16 kHz mono; `test_browser_webm_recording_decodes` proves the decode path works. Duration checks reject clips under 0.5 s or over 120 s.

**Interview questions**
- *Why not record at 48 kHz for better quality?* "Whisper resamples to 16 kHz anyway; a higher rate only increases upload size. What actually improves accuracy is a closer microphone and less noise."
- *What broke during development?* "A newer PyAV release removed an argument faster-whisper still passes, so decoding failed. My WebM test caught it, and I pinned `av<17`. It's a good example of why you test integration paths, not just your own functions."

---

## 5. TTS architecture

**Classic neural TTS pipeline:**
1. Text normalisation: "14416" → spoken form, abbreviations expanded.
2. Grapheme-to-phoneme conversion.
3. Acoustic model (Tacotron 2, FastSpeech 2) predicts a Mel spectrogram.
4. Vocoder (WaveNet, HiFi-GAN) turns the spectrogram into a waveform.

End-to-end models (VITS, used by Meta MMS-TTS) do all of this in one network. Microsoft's neural voices (which `edge-tts` uses) are production systems of this kind.

**In the code (`tts.py`).** `clean_for_speech` removes citation markers, URLs and markdown, which sound terrible when read aloud. `EdgeTTS` streams MP3 chunks from the Edge voice service (`hi-IN-SwaraNeural`, `en-IN-NeerjaNeural`). `MacSayTTS` calls macOS `say` and writes 16-bit WAV, falling back to the default voice if Lekha or Rishi isn't installed. Voice selection follows `reply_language`, and Hindi replies are always in Devanagari, because Hindi voices read romanised Hindi badly.

**Alternatives and trade-offs.** edge-tts: excellent quality and free, but online, unofficial and may break. macOS say: offline and robust, but robotic. Piper / MMS-TTS / Indic Parler-TTS: open models you can run locally, but with more setup and some licence restrictions (MMS is non-commercial). Cloud TTS (Azure, Google): paid but supported.

**Interview questions**
- *Why does the system prompt ask for 2–4 sentences with no lists?* "Answers are heard, not read. Long or formatted answers are hard to follow by ear, and TTS time grows with length, which adds latency."

---

## 6. LLM inference and prompt engineering

**How inference works.**
1. Text is split into **tokens**.
2. In the *prefill* phase, the model processes the whole prompt in parallel.
3. In the *decode* phase, it generates one token at a time, each conditioned on all the previous ones (autoregressive), reusing cached attention keys and values (the **KV cache**).
4. **Temperature** scales the probabilities (low → more deterministic); **top-p** samples from the smallest set of tokens covering probability p.
5. Latency ≈ time to first token (grows with prompt length) + output tokens × time per token. So long prompts and long answers both cost time.

**Chat format.** Messages with roles `system` (rules), `user` and `assistant`. The server applies the model's chat template. ConverseLab uses the **OpenAI-compatible Chat Completions** format, so the same client works with the Hugging Face router, Ollama, Groq or vLLM. Changing provider means editing `.env`, not code. Keys come only from the environment.

**The prompt (`SYSTEM_PROMPT` in `conversation.py`).** Five numbered rules: language and length; grounding with `[n]` citations and an explicit "I don't know" path; no diagnosis or medicines; empathy first; use history for follow-ups. The user message is `CONTEXT: [1]… [2]…` followed by the question.

**Model choice.** CareBot used `falcon-7b-instruct` via the old HF Inference API. Falcon-7B's training data is mostly English and web text, and it is weak in Hindi. For this project I chose **Qwen2.5-7B-Instruct** (multilingual, good instruction following, available through HF Inference Providers) with **Ollama `qwen2.5:3b`** as a fully local option on the M2. Temperature 0.3 keeps answers factual.

**Interview questions**
- *How do you stop the model inventing facts?* "Three layers: the prompt requires every fact to come from the numbered passages and allows 'I don't know'; low temperature; and output checks. The honest answer is that prompting reduces but doesn't eliminate hallucination. That's why faithfulness evaluation is my next step."
- *Why not fine-tune?* "Fine-tuning changes style and behaviour; it isn't a reliable way to add facts, and it's expensive to update. RAG keeps facts in documents I can cite and update in minutes."

---

## 7. Conversation memory and context management

**What.** HTTP is stateless, so the server keeps a `Session` per conversation (`sessions.py`) and sends recent history with every LLM call.

**How in the code.**
- `Session.history` is a `deque(maxlen=2 × HISTORY_TURNS)`, a sliding window, so prompt size (and cost and latency) stays bounded.
- The **user question is stored without the retrieved passages**: passages are added only to the *current* turn's prompt. Otherwise the context would fill with stale passages.
- The system prompt is rebuilt each turn (so the language can change).
- `test_history_is_sent_to_llm` verifies that the follow-up question "How is it treated?" reaches the model together with the earlier exchange.

**Known gap.** Retrieval uses only the current message. "How is it treated?" has no topic word, so retrieval may miss. The standard fix is **query rewriting**: ask the LLM to turn the follow-up into a standalone question ("How is depression treated?") before retrieving. This is a good "what would you improve?" answer.

**Alternatives.** Summary memory (an LLM periodically summarises old turns); token-budget trimming instead of turn counts; long-term memory stored in a vector DB, which is inappropriate here for privacy reasons.

---

## 8. Embeddings and vector databases

**Embeddings.** A neural encoder maps text to a fixed-length vector so that similar meanings are close together. **multilingual-E5-small** (Microsoft, 384 dimensions, ~118M parameters) was trained with *contrastive learning* on large multilingual text pairs: matching pairs are pulled together and non-matching ones pushed apart. So "डिप्रेशन का इलाज" and "treatment for depression" land near each other. That is what enables **cross-lingual retrieval**. E5 expects the prefixes `query:` and `passage:` (see `embedders.py`); leaving them out measurably hurts.

**Similarity.** Vectors are L2-normalised, so **cosine similarity = dot product**. Search is one matrix–vector product (`store.py`).

**Vector databases.** FAISS, Chroma, Qdrant, pgvector and Milvus add **approximate nearest-neighbour** indexes (HNSW graphs, IVF clustering, product quantisation) to search millions of vectors quickly, plus persistence, filtering and updates. With 23 chunks, exact NumPy search takes under a millisecond, so a vector DB would add dependencies without benefit. The store's interface (`add` / `search` / `save` / `load`) mirrors those libraries, so swapping one in is local.

**TF-IDF baseline.** It counts character n-grams weighted by rarity. It needs no download and is explainable, but it is purely lexical, so it can't match across scripts. The evaluation measured this: Hindi queries against English-only documents gave Recall@1 = 0.111.

**Interview questions**
- *Why did you build your own vector store?* "Scale. At hundreds of chunks, exact search is faster than any ANN index and has no recall loss. I'd move to FAISS-HNSW or pgvector around 100k chunks, or when I need metadata filtering and concurrent writes."
- *Why E5 and not OpenAI embeddings?* "It runs locally, so text doesn't leave the machine; it's free, multilingual including Hindi, and small enough for a laptop."

---

## 9. RAG: retrieval and grounding

**Plain generation vs RAG.** Plain generation answers from what the model memorised during training: the knowledge may be outdated, unverifiable and possibly hallucinated, with no source. **RAG** first *retrieves* relevant passages from a curated corpus, then asks the model to answer *from those passages*, citing them. The benefits: fresh, controllable, auditable knowledge and fewer hallucinations. The costs: answer quality is capped by retrieval quality, and extra latency.

**Pipeline in the code.**
- **Ingest** (`ingest.py`): read .md/.txt/.pdf and parse the front-matter (title, source URL, publisher).
- **Chunk** (`chunk_text`): pack paragraphs up to 600 characters with 100 characters of overlap, split long paragraphs at sentence ends (including the Hindi danda "।"), and turn headings into "Heading:" so each chunk keeps its context.
- **Embed and index**: content-hash chunk ids make re-ingesting the same file idempotent (`test_ingest_is_idempotent`).
- **Retrieve**: top-k = 3.
- **Generate** with numbered context; the sources go to the UI with title, link and score.

**Chunk-size trade-off.** Small chunks give precise retrieval but lose context; large chunks keep context but dilute the embedding and cost more prompt tokens. 600 characters is about 3–5 sentences, roughly one idea.

**Interview questions**
- *How would you know RAG is working?* "Separately measure retrieval (Recall@k and MRR on labelled questions, which I have) and generation faithfulness (does every claim follow from the cited passage?). Plus end-to-end checks such as citation rate and source hit rate."
- *What if retrieval returns nothing relevant?* "The prompt tells the model to say it doesn't know and point to a professional. `MIN_SCORE` can enforce a similarity threshold, so weak passages are never shown."

---

## 10. FastAPI backend architecture

- **FastAPI** is built on **Starlette** (ASGI web framework) and **Pydantic** (data validation). Request bodies are Pydantic models (`ChatRequest`, etc.); invalid input automatically gets a 422 with details, and the OpenAPI docs at `/docs` are generated from the same schemas.
- **async vs threads.** `async def` endpoints run on the event loop; blocking work (Whisper, `requests` to the LLM) is pushed to a thread pool with `run_in_threadpool` so one slow transcription doesn't freeze other requests. `edge-tts` is natively async.
- **Lifespan.** Components are created once at startup (`lifespan`) and stored on `app.state`, so models aren't reloaded per request. The KB is built or loaded at startup.
- **App factory.** `create_app(settings, kb=…, llm=…)` enables tests with fakes (`tests/conftest.py`); 49 tests run in about 2 seconds with no network.
- **Errors.** Explicit status codes (400 / 404 / 413 / 415 / 422 / 503) and a custom handler that turns `SessionNotFound` into a 404.

**Interview questions**
- *Why FastAPI over Flask (which you used in CareBot)?* "Type-checked validation, automatic API docs, and native async, which matters when I'm waiting on network calls to an LLM and TTS service while also running CPU-bound STT."

---

## 11. Session management

`SessionStore` is a dict guarded by a `threading.Lock` (requests run in multiple threads). Sessions expire after `SESSION_TTL_MIN` of inactivity, and when the store is full the least recently used session is evicted (`_purge`). Ids are random UUID4 hex strings. Nothing goes to disk (privacy by design), so a restart forgets all sessions; the UI detects the resulting 404 and starts a new one.

**Scaling.** With several worker processes, an in-memory dict breaks (each worker has its own). You'd use Redis with key expiry (TTL), plus authentication so one user can't read another's session id.

---

## 12. Latency optimisation

**Budget.** End-to-end ≈ upload + STT + retrieval + LLM (time to first token + generation) + TTS + download. `timings_ms` reports each stage; the conversation evaluation reports p50 and p95. p95 matters because the slowest replies are the ones users remember.

**Levers already used.** int8 Whisper `small`; VAD (less audio to decode); models loaded once at startup; short spoken-style answers (fewer output tokens); exact vector search (under 1 ms); history window (bounded prompt).

**Next levers.**
1. **Streaming**: transcribe while the user speaks; stream LLM tokens; send the first sentence to TTS while the rest is still generating. This cuts *time to first audio*, the metric users feel.
2. A smaller or faster LLM (3B local, or Groq's fast hardware).
3. `mlx-whisper` on the Apple GPU.
4. Caching TTS for fixed messages (the safety template).
5. Warm-up requests at startup.

---

## 13. Evaluation metrics (`evaluation/`)

- **WER** = (S + D + I) / N words, via Levenshtein dynamic programming (`metrics.edit_distance`). **CER** is the same over characters. CER is more forgiving and more informative for Hindi, where one wrong vowel sign makes the whole word wrong under WER. Use **corpus-level** WER (total errors ÷ total words), not the mean of sentence WERs, which over-weights short sentences. Normalise both sides first (case, punctuation, danda, nukta).
- **Language-ID accuracy**, and **RTF** = processing time ÷ audio duration.
- **Recall@k** (hit rate) and **MRR** for retrieval. Watch out for small corpora: with 4 documents, Recall@3 is almost always 1. Recall@1 and MRR were the meaningful numbers.
- **Language consistency, safety routing accuracy, source hit rate, citation rate, latency p50/p95** for the end-to-end system.
- **Error logging**: every failure is saved to `results/errors_*.jsonl`. One bad sample doesn't abort a run, and you can read the actual failures. That is how the Hinglish-answered-in-English case was found.

**Interview questions**
- *Your WER is on TTS audio. Is that valid?* "It's a valid regression test (reproducible and licence-free), but it's an optimistic lower bound: no accents, noise or disfluency. I state that in the report. The next step is a consented, recorded set."
- *Technical vs clinical validation?* "Technical: does the software work as designed, measured with WER, retrieval recall and latency. Clinical: does it accurately identify people with a condition compared with a psychiatrist's assessment (sensitivity, specificity, AUC) in the real population. That needs ethics approval, consent and clinical oversight. My project does only the first."

---

## 14. Multilingual challenges (Hindi–English)

- **Script**: Hindi may come as Devanagari or romanised ("mujhe neend nahi aati"). `lang.detect_language` uses the share of Devanagari letters plus a list of Hinglish marker words.
- **Code-mixing**: Indian speakers mix English words into Hindi sentences. ASR may write those words in either script; scoring without transliteration over-counts errors.
- **Spelling variation**: nukta (ज़ vs ज), anusvara vs half-nasal, chandrabindu. `normalize()` removes the nukta to unify them.
- **Tokenisation cost**: most LLM tokenizers split Devanagari into many more tokens per word than English, so Hindi prompts are longer, slower and costlier.
- **LID on short clips** is unreliable; Hinglish is often labelled as Urdu (spoken Hindi and Urdu are very close). That is why the UI offers an explicit language choice.
- **Reply language policy** (`reply_language`): an explicit choice wins; in auto mode, Hindi or Hinglish input gets a Devanagari Hindi reply (better TTS). `language_consistent` checks the output, and the manager retries once with a stricter instruction.
- **TTS** reads romanised Hindi poorly, hence the Devanagari policy.
- **Resources**: Hindi has much less labelled data than English. Indic-specific models (AI4Bharat IndicConformer, IndicTrans2, Indic Parler-TTS, Sarvam) exist for these reasons.

---

## 15. Responsible AI and clinical limitations

See [SAFETY.md](SAFETY.md). The points you must be able to explain:
- Why the **crisis gate runs before the LLM** and uses a fixed message: deterministic behaviour in the highest-risk moment.
- Why keyword detection is a **backstop, not a risk model**: unknown false-negative rate.
- The **no-diagnosis** rule, and that it is enforced in the output, not only in the prompt.
- **Data minimisation**: audio deleted, sessions in memory with a TTL, metadata-only logs, hashed ids.
- **Bias**: ASR and LLMs perform worse for some accents, dialects and genders, so evaluation must be broken down by subgroup.
- What real research would require: IEC approval, consent, DPDP Act compliance, clinical escalation, validation against a reference standard.

**Interview questions**
- *A user says something worrying in an indirect way that your keywords miss. What happens?* "The LLM still sees it, and the prompt tells it to respond with empathy and point to professional help. Tele-MANAS is in the knowledge base. But I can't guarantee it. In a real study, every conversation with risk indicators would need human review, and I'd add a trained multilingual classifier with high recall, keeping keywords as a backstop."
- *Should this system ever diagnose?* "A conversational agent can at most *screen*: for example, administer a validated questionnaire such as PHQ-9 and flag scores for clinician review. Diagnosis remains a clinician's job. Any screening claim must be validated against clinical assessment first."

---

## Quick self-test before the interview

Can you, without notes:
1. draw the architecture and name what each arrow carries;
2. explain the log-Mel spectrogram, the 30-second window and the language token;
3. explain why Hindi queries failed with TF-IDF and how E5 fixes it;
4. compute WER for a 5-word sentence with one substitution and one insertion (answer: 2/5 = 0.4);
5. explain what happens, step by step, when someone types a crisis sentence;
6. say what you would build next, and why?
