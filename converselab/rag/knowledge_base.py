"""KnowledgeBase = ingestion + embedder + vector store, behind one small API."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from .embedders import TfidfEmbedder, make_embedder
from .ingest import SUPPORTED_EXTENSIONS, chunk_document, load_document
from .store import Hit, VectorStore

log = logging.getLogger(__name__)


class KnowledgeBase:
    def __init__(self, embedder, chunk_chars: int = 600, chunk_overlap: int = 100,
                 index_dir: Path | None = None):
        self.embedder = embedder
        self.chunk_chars = chunk_chars
        self.chunk_overlap = chunk_overlap
        self.index_dir = index_dir
        self.store = VectorStore()
        self._all_chunks = []  # needed to refit TF-IDF when documents are added

    @classmethod
    def from_settings(cls, settings) -> "KnowledgeBase":
        embedder = make_embedder(settings.embedding_backend, settings.embedding_model)
        return cls(embedder, settings.chunk_chars, settings.chunk_overlap, settings.index_dir)

    @property
    def backend(self) -> str:
        return self.embedder.name

    def __len__(self) -> int:
        return len(self.store)

    def documents(self) -> list[dict]:
        seen = {}
        for c in self.store.chunks:
            d = seen.setdefault(c.doc_id, {"doc_id": c.doc_id, "title": c.meta.get("title"),
                                           "source_url": c.meta.get("source_url"), "chunks": 0})
            d["chunks"] += 1
        return list(seen.values())

    # --- ingestion -------------------------------------------------------------------------
    def ingest_file(self, path: str | Path, doc_id: str | None = None) -> int:
        doc = load_document(path, doc_id)
        chunks = chunk_document(doc, self.chunk_chars, self.chunk_overlap)
        if isinstance(self.embedder, TfidfEmbedder):
            # TF-IDF's vocabulary depends on the whole corpus: refit and re-embed everything.
            known = {c.chunk_id for c in self._all_chunks}
            new = [c for c in chunks if c.chunk_id not in known]
            self._all_chunks.extend(new)
            texts = [c.text for c in self._all_chunks]
            self.embedder.fit(texts)
            self.store.reset()
            self.store.add(self._all_chunks, self.embedder.embed_passages(texts))
            return len(new)
        known = {c.chunk_id for c in self._all_chunks}
        new = [c for c in chunks if c.chunk_id not in known]
        if not new:
            return 0
        self.store.add(new, self.embedder.embed_passages([c.text for c in new]))
        self._all_chunks.extend(new)
        return len(new)

    def ingest_dir(self, directory: str | Path) -> int:
        total = 0
        for path in sorted(Path(directory).iterdir()):
            if path.suffix.lower() in SUPPORTED_EXTENSIONS and not path.name.startswith(("_", ".")) \
                    and path.name.lower() != "readme.md":
                total += self.ingest_file(path)
        log.info("ingested %d chunks from %s", total, directory)
        return total

    # --- persistence (only worth it for the e5 backend; TF-IDF rebuilds in milliseconds) -----
    def save(self) -> None:
        if self.index_dir is None or isinstance(self.embedder, TfidfEmbedder):
            return
        self.store.save(self.index_dir)
        (self.index_dir / "meta.json").write_text(json.dumps({"model": getattr(self.embedder, "model_name", "")}))

    def try_load(self) -> bool:
        if self.index_dir is None or isinstance(self.embedder, TfidfEmbedder):
            return False
        meta = self.index_dir / "meta.json"
        if not meta.exists() or json.loads(meta.read_text()).get("model") != getattr(self.embedder, "model_name", ""):
            return False
        self.store = VectorStore.load(self.index_dir)
        self._all_chunks = list(self.store.chunks)
        return True

    # --- retrieval ---------------------------------------------------------------------------
    def search(self, query: str, k: int = 3, min_score: float = 0.0) -> list[Hit]:
        if not query.strip() or not len(self.store):
            return []
        return self.store.search(self.embedder.embed_query(query), k=k, min_score=min_score)
