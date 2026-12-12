"""Text -> vector.

Two interchangeable backends:

* `E5Embedder` (default): intfloat/multilingual-e5-small, a 118M-parameter multilingual sentence
  encoder. Hindi and English texts land in the SAME vector space, so a Hindi question can
  retrieve an English passage (cross-lingual retrieval). E5 was trained with the prefixes
  "query: " and "passage: ", and works noticeably worse without them.
* `TfidfEmbedder`: character n-gram TF-IDF. No model download, instant, good for tests and as a
  lexical baseline, but it CANNOT match a Hindi query to an English passage, because they share
  no characters. The retrieval evaluation measures exactly this gap.

Both return L2-normalised vectors, so cosine similarity is just a dot product.
"""
from __future__ import annotations

import numpy as np


class E5Embedder:
    name = "e5"

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small", device: str | None = None):
        from sentence_transformers import SentenceTransformer  # imported lazily: pulls in torch

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)

    def fit(self, passages: list[str]) -> None:  # pretrained: nothing to fit
        return None

    def _encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"passage: {t}" for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([f"query: {text}"])[0]


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=1)
        self._fitted = False

    def fit(self, passages: list[str]) -> None:
        self.vectorizer.fit(passages)
        self._fitted = True

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfEmbedder must be fitted on the corpus first")
        m = self.vectorizer.transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text])[0]


def make_embedder(backend: str, model_name: str):
    if backend == "tfidf":
        return TfidfEmbedder()
    if backend == "e5":
        return E5Embedder(model_name)
    raise ValueError(f"Unknown EMBEDDING_BACKEND {backend!r} (use 'e5' or 'tfidf')")
