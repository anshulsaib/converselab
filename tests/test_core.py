import time

import pytest
from conftest import FakeLLM

from converselab.conversation import ConversationManager
from converselab.lang import detect_language, language_consistent, normalize, reply_language
from converselab.llm import OfflineLLM
from converselab.rag.ingest import chunk_text
from converselab.safety import contains_crisis_language, flags_diagnosis
from converselab.sessions import SessionNotFound, SessionStore
from converselab.tts import clean_for_speech


# ---------------------------------------------------------------- language
@pytest.mark.parametrize("text,expected", [
    ("I have been feeling low", "en"),
    ("मुझे नींद नहीं आती", "hi"),
    ("mujhe neend nahi aati", "hi-Latn"),
    ("12345 !!", "unknown"),
])
def test_detect_language(text, expected):
    assert detect_language(text) == expected


def test_reply_language_rules():
    assert reply_language("en", "hi") == "en"          # explicit choice wins
    assert reply_language("auto", "hi-Latn") == "hi"   # Hinglish -> Hindi reply
    assert reply_language("auto", "en") == "en"


def test_language_consistency_allows_english_terms_in_hindi():
    assert language_consistent("Tele-MANAS हेल्पलाइन 14416 पर मुफ़्त काउंसलिंग मिलती है", "hi")
    assert not language_consistent("Call Tele-MANAS on 14416 for free counselling", "hi")
    assert language_consistent("Call Tele-MANAS on 14416", "en")


def test_normalize_nukta():
    assert normalize("ज़्यादा") == normalize("ज्यादा")


# ---------------------------------------------------------------- safety
@pytest.mark.parametrize("text", ["I want to die", "sometimes I think about suicide", "main marna chahta hoon",
                                  "मैं खुद को नुकसान पहुँचाना चाहती हूँ", "I feel like ending my life. I want to end my life"])
def test_crisis_detected(text):
    assert contains_crisis_language(text)


@pytest.mark.parametrize("text", ["I died laughing at that movie", "What is depression?", "नींद कैसे सुधारें"])
def test_no_false_crisis_on_ordinary_text(text):
    assert not contains_crisis_language(text)


def test_diagnosis_flag():
    assert flags_diagnosis("Based on what you said, you have depression.")
    assert flags_diagnosis("आपको डिप्रेशन है")
    assert not flags_diagnosis("Depression is a common mental disorder [1].")


# ---------------------------------------------------------------- chunking
def test_chunking_respects_size_and_overlap():
    text = "\n\n".join(f"Sentence number {i} is here. Another sentence {i} follows." for i in range(40))
    chunks = chunk_text(text, max_chars=200, overlap=40)
    assert all(len(c) <= 200 for c in chunks)
    assert len(chunks) > 5
    # overlap: the start of a chunk repeats words from the end of the previous one
    assert any(chunks[i + 1].split()[0] in chunks[i] for i in range(len(chunks) - 1))


def test_chunking_splits_hindi_on_danda():
    text = "यह पहला वाक्य है। " * 60
    chunks = chunk_text(text, max_chars=150, overlap=20)
    assert all(len(c) <= 150 for c in chunks)


def test_chunking_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("abc", max_chars=10, overlap=10)


# ---------------------------------------------------------------- retrieval
def test_retrieval_english(kb):
    assert kb.search("free mental health helpline number in India")[0].doc_id.startswith("telemanas")


def test_retrieval_hindi_same_script(kb):
    assert kb.search("एंग्जायटी के लक्षण क्या हैं")[0].doc_id == "anxiety_who_hi"


def test_ingest_is_idempotent(kb):
    n = len(kb)
    from converselab.config import ROOT
    assert kb.ingest_file(ROOT / "data" / "kb" / "telemanas_en.md") == 0
    assert len(kb) == n


# ---------------------------------------------------------------- sessions
def test_session_ttl_expiry():
    store = SessionStore(ttl_min=1)
    s = store.create("en")
    s.last_active = time.time() - 120
    with pytest.raises(SessionNotFound):
        store.get(s.id)


def test_session_history_window():
    store = SessionStore(history_turns=2)
    s = store.create()
    for i in range(5):
        s.add("user", f"q{i}", "en")
        s.add("assistant", f"a{i}", "en")
    assert [m["content"] for m in s.messages()] == ["q3", "a3", "q4", "a4"]


def test_session_capacity_lru():
    store = SessionStore(max_sessions=2)
    a = store.create(); store.create(); store.create()
    assert len(store) == 2
    with pytest.raises(SessionNotFound):
        store.get(a.id)


# ---------------------------------------------------------------- conversation manager
def test_history_is_sent_to_llm(kb):
    llm = FakeLLM()
    cm = ConversationManager(kb, llm)
    s = SessionStore().create("en")
    cm.respond(s, "What is depression?")
    cm.respond(s, "How is it treated?")
    msgs = llm.calls[-1]
    assert msgs[0]["role"] == "system"
    assert [m["content"] for m in msgs[1:3]] == ["What is depression?", "Depression is treatable [1]."]
    assert "CONTEXT:" in msgs[-1]["content"]


def test_wrong_language_triggers_one_retry(kb):
    llm = FakeLLM(replies=["This is English, not Hindi.", "यह हिंदी में जवाब है [1]"])
    cm = ConversationManager(kb, llm)
    r = cm.respond(SessionStore().create("hi"), "डिप्रेशन क्या है")
    assert r.language_retry and r.language_ok and r.reply.startswith("यह")
    assert "wrong language" in llm.calls[1][0]["content"]


def test_diagnostic_output_is_replaced(kb):
    cm = ConversationManager(kb, FakeLLM(replies=["From your symptoms, you have depression."]))
    r = cm.respond(SessionStore().create("en"), "I feel sad every day, do I have depression?")
    assert r.diagnosis_blocked and "can't tell" in r.reply


def test_offline_llm_prefers_same_language_passage(kb):
    cm = ConversationManager(kb, OfflineLLM())
    r = cm.respond(SessionStore().create("hi"), "Tele-MANAS हेल्पलाइन क्या है")
    assert r.language_ok and "14416" in r.reply


def test_clean_for_speech():
    assert clean_for_speech("Call **14416** [1][2] see https://x.org now") == "Call 14416 see now"
