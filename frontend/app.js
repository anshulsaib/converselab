// ConverseLab front end: plain JavaScript, no build step.
// Flow: record (MediaRecorder) or upload -> POST /api/voice-turn -> show transcript, reply, sources -> play audio.
const $ = (id) => document.getElementById(id);
const state = { sessionId: null, recorder: null, chunks: [], busy: false };

function setStatus(text) { $("status").textContent = text; }
function setBusy(b) {
  state.busy = b;
  $("record").disabled = b;
  $("textInput").disabled = b;
  document.querySelector("#textForm button").disabled = b;
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail || body);
    const err = new Error(detail || `HTTP ${res.status}`);
    err.status = res.status;
    throw err;
  }
  return body;
}

async function newSession() {
  const data = await api("/api/sessions", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ language: $("language").value }),
  });
  state.sessionId = data.session_id;
  $("log").innerHTML = "";
  setStatus("Ready");
}

function addMessage(kind, html) {
  const div = document.createElement("div");
  div.className = `msg ${kind}`;
  div.innerHTML = html;
  $("log").appendChild(div);
  $("log").scrollTop = $("log").scrollHeight;
  return div;
}

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function renderReply(r) {
  const t = r.timings_ms || {};
  const timing = Object.entries(t).map(([k, v]) => `${k} ${Math.round(v)} ms`).join(" · ");
  const sources = (r.sources || []).map((s, i) => {
    const title = esc(s.title);
    const link = s.source_url ? `<a href="${esc(s.source_url)}" target="_blank" rel="noopener">${title}</a>` : title;
    return `<li>[${i + 1}] ${link} <span class="meta">score ${s.score}</span></li>`;
  }).join("");
  const flags = [];
  if (r.safety_triggered) flags.push("safety response");
  if (r.diagnosis_blocked) flags.push("diagnostic claim blocked");
  if (!r.language_ok) flags.push("language mismatch");
  if (r.tts_error) flags.push(`TTS: ${esc(r.tts_error)}`);
  const div = addMessage(`bot${r.safety_triggered ? " safety" : ""}`,
    `<div>${esc(r.reply)}</div>
     ${sources ? `<ol class="sources">${sources}</ol>` : ""}
     <div class="meta">${esc(r.reply_language)} · ${esc(r.model)}${flags.length ? " · " + flags.join(" · ") : ""}<br>${timing}</div>`);
  if (r.audio_base64) {
    const audio = document.createElement("audio");
    audio.controls = true;
    audio.src = `data:${r.audio_mime};base64,${r.audio_base64}`;
    div.appendChild(audio);
    audio.play().catch(() => {}); // autoplay may be blocked until the user interacts
  }
}

async function withSession(fn) {
  if (!state.sessionId) await newSession();
  try { return await fn(); }
  catch (e) {
    if (e.status === 404) { await newSession(); return fn(); } // session expired: start a fresh one
    throw e;
  }
}

async function sendAudio(blob, filename) {
  setBusy(true); setStatus("Transcribing and thinking…");
  try {
    const r = await withSession(() => {
      const fd = new FormData();
      fd.append("session_id", state.sessionId);
      fd.append("file", blob, filename);
      fd.append("language", $("language").value);
      fd.append("speak", $("speak").checked);
      return api("/api/voice-turn", { method: "POST", body: fd });
    });
    const tr = r.transcript;
    const warn = tr.warnings && tr.warnings.length ? ` · ⚠ ${tr.warnings.join(", ")}` : "";
    addMessage("user", `<div>${esc(tr.text)}</div><div class="meta">🎙 detected ${esc(tr.language)} (p=${tr.language_probability}) · ${tr.duration_s}s audio${warn}</div>`);
    renderReply(r);
    setStatus("Ready");
  } catch (e) {
    addMessage("error", esc(e.message)); setStatus("Error");
  } finally { setBusy(false); }
}

async function sendText(text) {
  setBusy(true); setStatus("Thinking…");
  addMessage("user", esc(text));
  try {
    const r = await withSession(() => api("/api/chat", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.sessionId, message: text, language: $("language").value }),
    }));
    if ($("speak").checked && state.ttsEngine !== "none") {
      try {
        const res = await fetch("/api/tts", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: r.reply, language: r.reply_language }) });
        if (res.ok) {
          const buf = new Uint8Array(await res.arrayBuffer());
          let bin = ""; buf.forEach((b) => (bin += String.fromCharCode(b)));
          r.audio_base64 = btoa(bin); r.audio_mime = res.headers.get("content-type");
        } else { r.tts_error = (await res.json()).detail; }
      } catch (e) { r.tts_error = e.message; }
    }
    renderReply(r);
    setStatus("Ready");
  } catch (e) {
    addMessage("error", esc(e.message)); setStatus("Error");
  } finally { setBusy(false); }
}

function pickMime() {
  // Chrome/Firefox record WebM/Opus; Safari records MP4/AAC. faster-whisper decodes both.
  for (const m of ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"]) {
    if (window.MediaRecorder && MediaRecorder.isTypeSupported(m)) return m;
  }
  return "";
}

async function toggleRecording() {
  if (state.recorder && state.recorder.state === "recording") { state.recorder.stop(); return; }
  if (state.busy) return;
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
  catch (e) { addMessage("error", "Microphone permission denied or unavailable. You can upload an audio file instead."); return; }
  const mimeType = pickMime();
  state.recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
  state.chunks = [];
  state.recorder.ondataavailable = (e) => e.data.size && state.chunks.push(e.data);
  state.recorder.onstop = () => {
    stream.getTracks().forEach((t) => t.stop());
    $("record").classList.remove("recording"); $("record").textContent = "● Record";
    const type = state.recorder.mimeType || "audio/webm";
    const blob = new Blob(state.chunks, { type });
    if (blob.size < 2000) { addMessage("error", "Recording was empty or too short. Please try again."); setStatus("Ready"); return; }
    sendAudio(blob, type.includes("mp4") ? "recording.m4a" : "recording.webm");
  };
  state.recorder.start();
  $("record").classList.add("recording"); $("record").textContent = "■ Stop";
  setStatus("Recording… click Stop when done");
}

async function showHealth() {
  try {
    const h = await api("/api/health");
    state.ttsEngine = h.tts.engine;
    $("health").textContent = `LLM: ${h.llm.mode} (${h.llm.model}) · STT: whisper-${h.stt.model} · TTS: ${h.tts.engine} · KB: ${h.kb.documents} docs / ${h.kb.chunks} chunks (${h.kb.backend})`;
  } catch { $("health").textContent = "Backend not reachable."; }
}

$("record").addEventListener("click", toggleRecording);
$("audioFile").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) sendAudio(f, f.name); e.target.value = ""; });
$("textForm").addEventListener("submit", (e) => { e.preventDefault(); const t = $("textInput").value.trim(); if (t && !state.busy) { $("textInput").value = ""; sendText(t); } });
$("newSession").addEventListener("click", newSession);
$("language").addEventListener("change", newSession);
newSession().catch((e) => setStatus("Error: " + e.message));
showHealth();
