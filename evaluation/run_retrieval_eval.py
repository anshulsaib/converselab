"""Retrieval evaluation: Recall@1/@3 and MRR (document level) on a labelled query set.

Two experiments, each with TF-IDF and/or multilingual-E5:
  * kb=all     : full knowledge base (English + Hindi summaries).
  * kb=en-only : Hindi documents removed. Hindi queries must now retrieve ENGLISH passages,
                 which isolates cross-lingual retrieval ability.

Usage:
  python -m evaluation.run_retrieval_eval --backend tfidf
  python -m evaluation.run_retrieval_eval --backend e5        # downloads the model on first run
"""
from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict

from evaluation.common import DATA_DIR, ROOT, ErrorLog, save_result
from evaluation.metrics import latency_summary, recall_at_k, reciprocal_rank


def load_queries():
    with (DATA_DIR / "retrieval_eval.csv").open(encoding="utf-8") as f:
        return [{"query": r["query"], "language": r["language"], "relevant": set(r["relevant"].split("|"))}
                for r in csv.DictReader(f)]


def build_kb(backend: str, subset: str, model: str):
    from converselab.rag import KnowledgeBase
    from converselab.rag.embedders import make_embedder

    kb = KnowledgeBase(make_embedder(backend, model))
    for path in sorted((ROOT / "data" / "kb").glob("*.md")):
        if subset == "en-only" and path.stem.endswith("_hi"):
            continue
        kb.ingest_file(path)
    return kb


def ranked_docs(kb, query: str, depth: int = 10) -> list[str]:
    """Chunk hits -> unique document ids in rank order."""
    seen = []
    for h in kb.search(query, k=depth):
        if h.doc_id not in seen:
            seen.append(h.doc_id)
    return seen


def evaluate(backend: str, subset: str, model: str, errors: ErrorLog) -> dict:
    kb = build_kb(backend, subset, model)
    available = {d["doc_id"] for d in kb.documents()}
    per_lang = defaultdict(lambda: defaultdict(list))
    rows, lat = [], []
    for q in load_queries():
        relevant = q["relevant"] & available
        if not relevant:
            continue  # nothing retrievable in this KB subset
        try:
            t0 = time.perf_counter()
            docs = ranked_docs(kb, q["query"])
            lat.append((time.perf_counter() - t0) * 1000)
        except Exception as exc:  # noqa: BLE001
            errors.add(q["query"], exc, backend=backend, subset=subset)
            continue
        m = {"r@1": recall_at_k(docs, relevant, 1), "r@3": recall_at_k(docs, relevant, 3),
             "mrr": reciprocal_rank(docs, relevant)}
        for k, v in m.items():
            per_lang[q["language"]][k].append(v)
            per_lang["all"][k].append(v)
        rows.append({"query": q["query"], "language": q["language"], "top3": docs[:3], **m})
        if m["r@3"] == 0:
            errors.add(q["query"], "miss@3", backend=backend, subset=subset, top3=docs[:3], relevant=sorted(relevant))
    summary = {lang: {k: round(sum(v) / len(v), 3) for k, v in ms.items()} | {"n": len(ms["mrr"])}
               for lang, ms in per_lang.items()}
    return {"backend": backend, "subset": subset, "chunks": len(kb), "summary": summary,
            "query_latency_ms": latency_summary(lat), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["tfidf", "e5", "both"], default="tfidf")
    ap.add_argument("--model", default="intfloat/multilingual-e5-small")
    args = ap.parse_args()
    backends = ["tfidf", "e5"] if args.backend == "both" else [args.backend]
    errors = ErrorLog("retrieval")
    runs = []
    for b in backends:
        for subset in ("all", "en-only"):
            r = evaluate(b, subset, args.model, errors)
            runs.append(r)
            s = r["summary"]
            print(f"\n[{b} | kb={subset} | {r['chunks']} chunks]")
            for lang in ("all", "en", "hi", "hi-Latn"):
                if lang in s:
                    print(f"  {lang:8s} n={s[lang]['n']:2d}  R@1={s[lang]['r@1']:.3f}  R@3={s[lang]['r@3']:.3f}  MRR={s[lang]['mrr']:.3f}")
    print(f"\n{errors.count} misses/errors logged to {errors.path.name}")
    save_result(f"retrieval_{args.backend}", {"model": args.model, "runs": runs})


if __name__ == "__main__":
    main()
