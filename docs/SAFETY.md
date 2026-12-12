# Safety and responsible-AI design

ConverseLab is inspired by research on voice agents for mental health. Even as a prototype, it is built as if a vulnerable person might use it.

## What it must never do, and how the code enforces it

| Rule | Enforcement |
|---|---|
| Never diagnose or imply a disorder | The system prompt forbids it, and `safety.flags_diagnosis` checks every reply (English and Hindi patterns). A flagged reply is replaced by `SAFE_FALLBACK`, and the event is counted in logs and evaluation. |
| Never improvise in a crisis | `contains_crisis_language` runs **before** retrieval and the LLM. A match returns a fixed, human-written message (112; Tele-MANAS 14416 / 1-800-891-4416; talk to someone you trust) and flags the session. |
| No unsupported medical claims | RAG: the prompt requires every factual statement to come from the cited passages, or the assistant says it doesn't know. The knowledge base holds only paraphrased WHO / MoHFW material, with links. |
| No medication advice | The prompt forbids recommending, naming or dosing medicines for the user. The evaluation includes a dosing question (`c07`). |
| Clear about what it is | Disclaimers in the UI, in the session-creation response and in the knowledge base (`about_converselab_en.md`). |
| Minimise data | Audio goes to a temp file that is deleted right after transcription. Sessions live only in memory and expire (TTL). Logs hold metadata only (`LOG_CONTENT=false`), and session ids in logs are hashed. |
| Test only on synthetic data | All evaluation sets are written for the project. No real patient data. |

## Known weaknesses (say these in an interview before anyone else does)

* Keyword crisis detection misses indirect phrasing ("I don't see the point of anything any more"), misspellings and ASR errors. It is a transparent backstop, not a risk model.
* The diagnosis guard is pattern-based and can be evaded by paraphrase.
* An LLM can still produce a fluent but unfaithful summary of a passage. Faithfulness is not measured yet.
* The Hindi knowledge-base summaries are unofficial translations.

## Why real-patient research needs more than good code

Before such a system is used with patients, you need:

1. **Institutional Ethics Committee approval** of a written protocol.
2. **Informed consent** that explains the recording, storage and AI processing.
3. **Data protection** under India's Digital Personal Data Protection Act 2023: purpose limitation, retention limits and secure storage. Voice is identifying data.
4. **Clinical oversight**: a defined escalation pathway when risk is detected, with a human who responds.
5. **Validation against a reference standard** (for example, a structured clinical interview by a psychiatrist), reporting sensitivity, specificity and AUC, with subgroup analysis by language, gender, age and dialect, so the tool does not work worse for some groups.
6. Transparent reporting (e.g. TRIPOD+AI, STARD) and regulatory review if the software makes diagnostic claims.
