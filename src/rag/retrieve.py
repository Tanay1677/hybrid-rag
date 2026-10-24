"""FR-7 to FR-10: dense + BM25 retrieval, weighted RRF fusion, cross-encoder rerank."""
import functools
import math
from dataclasses import dataclass

from rag.config import CONFIG
from rag.index import Index, tokenize

MODES = ("hybrid", "dense", "sparse")


@dataclass
class Hit:
    chunk_id: str
    text: str
    metadata: dict
    dense_rank: int | None
    sparse_rank: int | None
    rrf_score: float
    rerank_score: float | None = None


def dense(idx: Index, q: str, k: int) -> list[str]:
    n = min(k, idx.col.count())
    if not n:
        return []
    vec = idx.embed([CONFIG["models"]["query_prefix"] + q])
    return idx.col.query(query_embeddings=vec, n_results=n, include=["distances"])["ids"][0]


def sparse(idx: Index, q: str, k: int) -> list[str]:
    toks = tokenize(q)
    bm25, ids = idx.sparse  # one read: an ingest may swap in a new index meanwhile
    if bm25 is None or not toks:
        return []
    docs, scores = bm25.retrieve([toks], k=min(k, len(ids)), show_progress=False)
    # bm25s returns k results even when no query term matched.
    return [ids[d] for d, s in zip(docs[0], scores[0]) if s > 0]


def rrf(lists: dict[str, list[str]], weights: dict[str, float], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for name, ids in lists.items():
        for rank, cid in enumerate(ids, 1):
            scores[cid] = scores.get(cid, 0.0) + weights[name] / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


@functools.cache
def _cross_encoder():
    from sentence_transformers import CrossEncoder  # slow import; only when really reranking
    return CrossEncoder(CONFIG["models"]["reranker"])


def cross_encoder(q: str, texts: list[str]) -> list[float]:
    logits = _cross_encoder().predict([(q, t) for t in texts])
    return [1 / (1 + math.exp(-float(x))) for x in logits]  # MS MARCO models output raw logits


def search(idx: Index, q: str, mode: str = "hybrid", weights: dict | None = None,
           rerank=cross_encoder, top_k: int | None = None) -> list[Hit]:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    r = CONFIG["retrieval"]
    lists = {}
    if mode in ("hybrid", "dense"):
        lists["dense"] = dense(idx, q, r["dense_k"])
    if mode in ("hybrid", "sparse"):
        lists["sparse"] = sparse(idx, q, r["sparse_k"])
    fused = rrf(lists, weights or r["weights"], r["rrf_k"])[: r["rerank_candidates"]]
    if not fused:
        return []

    got = idx.col.get(ids=[cid for cid, _ in fused], include=["documents", "metadatas"])
    by_id = dict(zip(got["ids"], zip(got["documents"], got["metadatas"])))
    ranks = {name: {cid: n for n, cid in enumerate(ids, 1)} for name, ids in lists.items()}
    hits = [Hit(cid, *by_id[cid], ranks.get("dense", {}).get(cid), ranks.get("sparse", {}).get(cid), score)
            for cid, score in fused]
    if rerank:
        for h, s in zip(hits, rerank(q, [h.text for h in hits])):
            h.rerank_score = s
        hits.sort(key=lambda h: -h.rerank_score)
    return hits[: top_k or r["rerank_keep"]]
