"""FastAPI application.

Run:  uvicorn converselab.main:app --reload
Docs: http://127.0.0.1:8000/docs  (interactive OpenAPI UI generated from the schemas below)
"""
from __future__ import annotations

import base64
import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import __version__
from .config import ROOT, Settings, get_settings
from .conversation import ConversationManager
from .event_log import EventLog
from .llm import make_llm
from .rag import KnowledgeBase
from .rag.ingest import SUPPORTED_EXTENSIONS
from .safety import DISCLAIMER
from .sessions import SessionNotFound, SessionStore
from .stt import STTError, WhisperTranscriber
from .tts import TTSError, make_tts

log = logging.getLogger("converselab")
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".webm", ".ogg", ".flac", ".mp4", ".aac"}
FRONTEND_DIR = ROOT / "frontend"

Lang = Literal["en", "hi", "auto"]


# ----------------------------------------------------------------------------- request schemas
class SessionCreate(BaseModel):
    language: Lang = "auto"


class ChatRequest(BaseModel):
    session_id: str
    message: str = Field(min_length=1, max_length=2000)
    language: Lang | None = None


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    language: Literal["en", "hi"] = "en"


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=3, ge=1, le=10)


# ----------------------------------------------------------------------------- helpers
async def _save_upload(upload: UploadFile, allowed: set[str], max_mb: int) -> str:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(415, f"Unsupported file type {suffix or '(none)'}; allowed: {sorted(allowed)}")
    data = await upload.read()
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise HTTPException(413, f"File larger than {max_mb} MB.")
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return path


def _stt_lang(language: str | None) -> str | None:
    return language if language in ("en", "hi") else None


# ----------------------------------------------------------------------------- app factory
def create_app(settings: Settings | None = None, *, kb=None, llm=None, stt=None, tts=None) -> FastAPI:
    """Components can be injected (tests use fakes); otherwise they are built from settings."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        st = app.state
        st.settings = settings
        st.events = EventLog(settings.log_dir, settings.log_content)
        st.sessions = SessionStore(settings.session_ttl_min, settings.max_sessions, settings.history_turns)
        st.kb = kb or KnowledgeBase.from_settings(settings)
        if not len(st.kb):
            if not st.kb.try_load():
                n = st.kb.ingest_dir(settings.kb_dir)
                st.kb.save()
                log.info("knowledge base: %d chunks (%s)", n, st.kb.backend)
        st.llm = llm or make_llm(settings)
        st.stt = stt or WhisperTranscriber(settings.stt_model, settings.stt_device, settings.stt_compute_type,
                                           settings.stt_beam_size)
        try:
            st.tts = tts or make_tts(settings)
        except Exception as exc:  # e.g. TTS_ENGINE=say on Linux: keep the app usable, text-only
            log.warning("TTS disabled: %s", exc)
            from .tts import NoTTS
            st.tts = NoTTS()
        st.conversation = ConversationManager(st.kb, st.llm, settings.top_k, settings.min_score, st.events)
        yield

    app = FastAPI(title="ConverseLab API", version=__version__, lifespan=lifespan,
                  description="Multilingual (Hindi-English) cascaded voice agent prototype. "
                              "Educational only; not a diagnostic tool.")

    @app.exception_handler(SessionNotFound)
    async def _session_missing(_: Request, exc: SessionNotFound):
        return JSONResponse(status_code=404, content={"detail": "Session not found or expired. Start a new session."})

    # --------------------------------------------------------------------- health
    @app.get("/api/health", tags=["system"])
    def health(request: Request):
        st = request.app.state
        return {"status": "ok", "version": __version__,
                "llm": {"mode": st.llm.name, "model": getattr(st.llm, "model", "")},
                "stt": {"model": getattr(st.stt, "model_size", "custom"), "loaded": getattr(st.stt, "loaded", True)},
                "tts": {"engine": st.tts.name},
                "kb": {"backend": st.kb.backend, "chunks": len(st.kb), "documents": len(st.kb.documents())},
                "sessions": len(st.sessions), "disclaimer": DISCLAIMER["en"]}

    # --------------------------------------------------------------------- sessions
    @app.post("/api/sessions", tags=["sessions"], status_code=201)
    def create_session(body: SessionCreate, request: Request):
        s = request.app.state.sessions.create(body.language)
        lang = body.language if body.language in ("en", "hi") else "en"
        return {"session_id": s.id, "language": s.language, "disclaimer": DISCLAIMER[lang]}

    @app.get("/api/sessions/{session_id}", tags=["sessions"])
    def get_session(session_id: str, request: Request):
        s = request.app.state.sessions.get(session_id)
        return {"session_id": s.id, "language": s.language, "turns": s.n_user_turns,
                "safety_flagged": s.safety_flagged,
                "history": [{"role": t.role, "content": t.content, "lang": t.lang} for t in s.history]}

    @app.delete("/api/sessions/{session_id}", tags=["sessions"])
    def delete_session(session_id: str, request: Request):
        if not request.app.state.sessions.delete(session_id):
            raise HTTPException(404, "Session not found.")
        return {"deleted": True}

    # --------------------------------------------------------------------- speech
    @app.post("/api/stt", tags=["speech"])
    async def transcribe(request: Request, file: UploadFile = File(...), language: Lang = Form("auto")):
        st = request.app.state
        path = await _save_upload(file, AUDIO_EXTENSIONS, st.settings.max_upload_mb)
        t0 = time.perf_counter()
        try:
            tr = await run_in_threadpool(st.stt.transcribe, path, _stt_lang(language))
        except STTError as exc:
            st.events.write("stt_error", error=str(exc))
            raise HTTPException(422, str(exc))
        finally:
            os.remove(path)  # audio is never kept
        ms = round((time.perf_counter() - t0) * 1000, 1)
        st.events.write("stt", language=tr.language, duration_s=tr.duration_s, latency_ms=ms, warnings=tr.warnings)
        return {**tr.to_dict(), "latency_ms": ms}

    @app.post("/api/tts", tags=["speech"])
    async def synthesize(body: TTSRequest, request: Request):
        tts = request.app.state.tts
        try:
            audio = await tts.synthesize(body.text, body.language)
        except TTSError as exc:
            raise HTTPException(503, str(exc))
        return Response(content=audio, media_type=tts.mime)

    # --------------------------------------------------------------------- chat
    @app.post("/api/chat", tags=["conversation"])
    async def chat(body: ChatRequest, request: Request):
        st = request.app.state
        session = st.sessions.get(body.session_id)
        result = await run_in_threadpool(st.conversation.respond, session, body.message, body.language)
        return result.to_dict()

    @app.post("/api/voice-turn", tags=["conversation"])
    async def voice_turn(request: Request, session_id: str = Form(...), file: UploadFile = File(...),
                         language: Lang | None = Form(None), speak: bool = Form(True)):
        """Full cascade: audio -> STT -> RAG + LLM -> TTS. Returns text, sources, audio and timings."""
        st = request.app.state
        session = st.sessions.get(session_id)
        lang = language or session.language
        path = await _save_upload(file, AUDIO_EXTENSIONS, st.settings.max_upload_mb)
        t0 = time.perf_counter()
        try:
            tr = await run_in_threadpool(st.stt.transcribe, path, _stt_lang(lang))
        except STTError as exc:
            st.events.write("stt_error", session_id, error=str(exc))
            raise HTTPException(422, str(exc))
        finally:
            os.remove(path)
        stt_ms = round((time.perf_counter() - t0) * 1000, 1)

        result = await run_in_threadpool(st.conversation.respond, session, tr.text, lang)
        out = {"transcript": tr.to_dict(), **result.to_dict(), "audio_base64": None, "audio_mime": None,
               "tts_error": None}
        out["timings_ms"] = {"stt": stt_ms, **result.timings_ms}
        if speak:
            t = time.perf_counter()
            try:
                audio = await st.tts.synthesize(result.reply, result.reply_language)
                out["audio_base64"] = base64.b64encode(audio).decode()
                out["audio_mime"] = st.tts.mime
            except TTSError as exc:
                out["tts_error"] = str(exc)
            out["timings_ms"]["tts"] = round((time.perf_counter() - t) * 1000, 1)
        out["timings_ms"]["end_to_end"] = round((time.perf_counter() - t0) * 1000, 1)
        st.events.write("voice_turn", session_id, timings_ms=out["timings_ms"], language=result.reply_language,
                        stt_language=tr.language, stt_warnings=tr.warnings, tts_error=out["tts_error"])
        return out

    # --------------------------------------------------------------------- knowledge base
    @app.get("/api/kb/documents", tags=["knowledge base"])
    def kb_documents(request: Request):
        return {"backend": request.app.state.kb.backend, "documents": request.app.state.kb.documents()}

    @app.post("/api/kb/ingest", tags=["knowledge base"], status_code=201)
    async def kb_ingest(request: Request, file: UploadFile = File(...)):
        st = request.app.state
        path = await _save_upload(file, SUPPORTED_EXTENSIONS, st.settings.max_upload_mb)
        doc_id = Path(file.filename).stem
        try:
            added = await run_in_threadpool(st.kb.ingest_file, path, doc_id)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        finally:
            os.remove(path)
        st.kb.save()
        st.events.write("kb_ingest", doc_id=doc_id, chunks_added=added)
        return {"doc_id": doc_id, "chunks_added": added, "total_chunks": len(st.kb)}

    @app.post("/api/retrieve", tags=["knowledge base"])
    def retrieve(body: RetrieveRequest, request: Request):
        st = request.app.state
        t0 = time.perf_counter()
        hits = st.kb.search(body.query, k=body.k)
        return {"query": body.query, "backend": st.kb.backend,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2), "hits": [h.to_dict() for h in hits]}

    # --------------------------------------------------------------------- frontend
    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

        @app.get("/", include_in_schema=False)
        def index():
            return FileResponse(FRONTEND_DIR / "index.html")

    return app


logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()
