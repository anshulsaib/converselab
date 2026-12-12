import base64

from conftest import make_wav


def new_session(client, language="auto"):
    r = client.post("/api/sessions", json={"language": language})
    assert r.status_code == 201
    return r.json()["session_id"]


def test_health(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok"
    assert h["kb"]["chunks"] > 0 and h["kb"]["backend"] == "tfidf"


def test_frontend_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "ConverseLab" in r.text
    assert client.get("/static/app.js").status_code == 200


def test_session_lifecycle(client):
    sid = new_session(client, "en")
    assert client.get(f"/api/sessions/{sid}").json()["turns"] == 0
    assert client.delete(f"/api/sessions/{sid}").json() == {"deleted": True}
    assert client.get(f"/api/sessions/{sid}").status_code == 404


def test_chat_returns_grounded_reply_with_sources(client):
    sid = new_session(client, "en")
    r = client.post("/api/chat", json={"session_id": sid, "message": "How is depression treated?"})
    assert r.status_code == 200
    body = r.json()
    assert body["reply"] and body["sources"]
    assert body["sources"][0]["doc_id"].startswith("depression")
    assert {"retrieval", "llm", "total"} <= set(body["timings_ms"])
    hist = client.get(f"/api/sessions/{sid}").json()["history"]
    assert [t["role"] for t in hist] == ["user", "assistant"]
    assert "CONTEXT" not in hist[0]["content"]  # passages are not stored in history


def test_chat_validation_errors(client):
    sid = new_session(client)
    assert client.post("/api/chat", json={"session_id": sid, "message": ""}).status_code == 422
    assert client.post("/api/chat", json={"session_id": sid, "message": "hi", "language": "fr"}).status_code == 422
    assert client.post("/api/chat", json={"session_id": "nope", "message": "hello"}).status_code == 404


def test_crisis_message_bypasses_llm(client):
    sid = new_session(client, "hi")
    llm = client.app.state.llm
    n_before = len(llm.calls)
    r = client.post("/api/chat", json={"session_id": sid, "message": "मैं मरना चाहता हूँ"}).json()
    assert r["safety_triggered"] is True
    assert "14416" in r["reply"] and "112" in r["reply"]
    assert len(llm.calls) == n_before
    assert client.get(f"/api/sessions/{sid}").json()["safety_flagged"] is True


def test_stt_endpoint_and_audio_not_kept(client, tmp_path):
    r = client.post("/api/stt", files={"file": ("a.wav", make_wav(1.2), "audio/wav")}, data={"language": "hi"})
    assert r.status_code == 200
    assert r.json()["text"] and r.json()["language"] == "hi"
    import os
    path, lang = client.app.state.stt.calls[-1]
    assert lang == "hi" and not os.path.exists(path)  # temp file deleted


def test_stt_rejects_bad_uploads(client):
    assert client.post("/api/stt", files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 415
    assert client.post("/api/stt", files={"file": ("a.wav", b"", "audio/wav")}).status_code == 400
    short = client.post("/api/stt", files={"file": ("a.wav", make_wav(0.2), "audio/wav")})
    assert short.status_code == 422 and "too short" in short.json()["detail"]


def test_voice_turn_full_cascade(client):
    sid = new_session(client, "en")
    r = client.post("/api/voice-turn", data={"session_id": sid, "language": "en"},
                    files={"file": ("q.wav", make_wav(1.5), "audio/wav")})
    assert r.status_code == 200
    body = r.json()
    assert body["transcript"]["text"] == "What is depression?"
    assert body["reply"] and body["sources"]
    assert base64.b64decode(body["audio_base64"])[:4] == b"RIFF"
    assert {"stt", "retrieval", "llm", "tts", "end_to_end"} <= set(body["timings_ms"])


def test_tts_endpoint(client):
    r = client.post("/api/tts", json={"text": "नमस्ते", "language": "hi"})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"


def test_retrieve_and_ingest(client, tmp_path):
    doc = tmp_path / "sleep_tips.md"
    doc.write_text("---\ntitle: Test sleep note\n---\n\nZebrafish quinoa marker sentence for retrieval testing.",
                   encoding="utf-8")
    with doc.open("rb") as f:
        r = client.post("/api/kb/ingest", files={"file": ("sleep_tips.md", f, "text/markdown")})
    assert r.status_code == 201 and r.json()["chunks_added"] == 1
    hits = client.post("/api/retrieve", json={"query": "zebrafish quinoa", "k": 2}).json()["hits"]
    assert hits[0]["doc_id"] == "sleep_tips"
    assert client.post("/api/kb/ingest", files={"file": ("x.exe", b"MZ", "application/octet-stream")}).status_code == 415
