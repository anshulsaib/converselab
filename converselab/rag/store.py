"""A minimal vector store: a NumPy matrix of normalised embeddings plus chunk metadata.

For a knowledge base of a few hundred chunks, exact search (one matrix-vector product) takes
well under a millisecond, so an approximate-nearest-neighbour library (FAISS, Chroma, pgvector)
would add dependencies without any benefit. The interface (`add`, `search`, `save`, `load`)
mirrors those libraries, so swapping one in later is a local change.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .ingest import Chunk


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    text: str
    score: float
    title: str
    source_url: str
    publisher: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class VectorStore:
    def __init__(self, dim: int | None = None):
        self.vectors = np.zeros((0, dim or 0), dtype=np.float32)
        self.chunks: list[Chunk] = []

    def __len__(self) -> int:
        return len(self.chunks)

    def reset(self) -> None:
        self.vectors = np.zeros((0, 0), dtype=np.float32)
        self.chunks = []

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return 0
        known = {c.chunk_id for c in self.chunks}
        keep = [i for i, c in enumerate(chunks) if c.chunk_id not in known]  # idempotent re-ingest
        if not keep:
            return 0
        vectors = np.asarray(vectors, dtype=np.float32)[keep]
        if len(self.vectors) and self.vectors.shape[1] != vectors.shape[1]:
            raise ValueError("embedding dimension changed; rebuild the index")
        self.vectors = vectors if not len(self.vectors) else np.vstack([self.vectors, vectors])
        self.chunks.extend(chunks[i] for i in keep)
        return len(keep)

    def search(self, query_vec: np.ndarray, k: int = 3, min_score: float = 0.0) -> list[Hit]:
        if not len(self.chunks):
            return []
        scores = self.vectors @ np.asarray(query_vec, dtype=np.float32)
        order = np.argsort(-scores)[:k]
        hits = []
        for i in order:
            s = float(scores[i])
            if s < min_score:
                continue
            c = self.chunks[i]
            hits.append(Hit(c.chunk_id, c.doc_id, c.text, round(s, 4), c.meta.get("title", c.doc_id),
                            c.meta.get("source_url", ""), c.meta.get("publisher", "")))
        return hits

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        (directory / "chunks.json").write_text(json.dumps(
            [{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "text": c.text, "meta": c.meta} for c in self.chunks],
            ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        store = cls()
        store.vectors = np.load(directory / "vectors.npy")
        store.chunks = [Chunk(**c) for c in json.loads((directory / "chunks.json").read_text(encoding="utf-8"))]
        return store
