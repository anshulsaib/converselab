"""Document ingestion: read .md / .txt / .pdf files and split them into overlapping chunks.

Markdown files may start with a simple front-matter block giving provenance, which is shown
to the user next to every answer that uses the document:

    ---
    title: Depression (WHO fact sheet summary)
    source_url: https://www.who.int/...
    publisher: World Health Organization
    language: en
    ---
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


@dataclass
class Document:
    doc_id: str
    text: str
    meta: dict = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    meta: dict


def _parse_front_matter(raw: str) -> tuple[dict, str]:
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", raw, re.S)
    if not m:
        return {}, raw
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, raw[m.end():]


def load_document(path: str | Path, doc_id: str | None = None) -> Document:
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type {ext!r}; use one of {sorted(SUPPORTED_EXTENSIONS)}")
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        text = "\n\n".join((p.extract_text() or "") for p in reader.pages)
        meta = {"title": path.stem}
    else:
        meta, text = _parse_front_matter(path.read_text(encoding="utf-8"))
    text = text.strip()
    if not text:
        raise ValueError(f"No extractable text in {path.name} (a scanned PDF would need OCR first)")
    meta.setdefault("title", path.stem)
    meta.setdefault("source_url", "")
    meta["filename"] = path.name
    return Document(doc_id=doc_id or path.stem, text=text, meta=meta)


_SENT_SPLIT = re.compile(r"(?<=[.!?।])\s+")


def chunk_text(text: str, max_chars: int = 600, overlap: int = 100) -> list[str]:
    """Paragraph-aware chunking.

    Paragraphs are packed into chunks of at most `max_chars`. A paragraph that is too long on its
    own is split at sentence boundaries (including the Hindi danda "।"). Consecutive chunks share
    roughly `overlap` characters so a fact cut at a boundary still appears whole in one chunk.
    Markdown headings are carried into the chunk that follows them, to keep context.
    """
    if overlap >= max_chars:
        raise ValueError("overlap must be smaller than max_chars")
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        if para.startswith("#"):  # markdown heading -> "Heading:" so it reads naturally in a passage
            para = para.lstrip("#").strip().rstrip(":") + ":"
        if len(para) <= max_chars:
            units.append(para)
        else:
            units.extend(s for s in _SENT_SPLIT.split(para) if s)

    chunks: list[str] = []
    current = ""
    for unit in units:
        while len(unit) > max_chars:  # a single sentence longer than max_chars: hard split
            chunks.append(unit[:max_chars])
            unit = unit[max_chars - overlap:]
        candidate = f"{current} {unit}".strip() if current else unit
        if len(candidate) <= max_chars:
            current = candidate
            continue
        chunks.append(current)
        tail = current[-overlap:] if overlap else ""
        if tail and " " in tail:
            tail = tail[tail.index(" ") + 1:]  # start the overlap on a word boundary
        current = f"{tail} {unit}".strip() if tail else unit
        if len(current) > max_chars:
            current = unit
    if current:
        chunks.append(current)
    # A chunk that is only a heading carries no information; merge it forward.
    merged: list[str] = []
    for c in chunks:
        if merged and merged[-1].endswith(":") and len(merged[-1]) < 80:
            merged[-1] = f"{merged[-1]} {c}"
        else:
            merged.append(c)
    return merged


def chunk_document(doc: Document, max_chars: int = 600, overlap: int = 100) -> list[Chunk]:
    out = []
    for i, text in enumerate(chunk_text(doc.text, max_chars, overlap)):
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
        out.append(Chunk(chunk_id=f"{doc.doc_id}#{i}-{digest}", doc_id=doc.doc_id, text=text,
                         meta={**doc.meta, "chunk_index": i}))
    return out
