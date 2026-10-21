import pytest

from rag.chunking import chunk
from rag.index import Index
from rag.ingest import Section
from rag.retrieve import rrf, search

TARGET = "Set max_retries to 7 in the ingest worker config."
OTHERS = [f"Filler paragraph number {i} about deploying builds." for i in range(12)]


def fake_embed(texts):
    # Queries point along e0; fillers sit near e0 but stay distinct (cos ~0.92, below dedup);
    # the target points away, so dense deliberately "misses" it.
    out = []
    for t in texts:
        v = [0.0] * 16
        if t == TARGET:
            v[0] = -1.0
        else:
            v[0] = 1.0
            if t in OTHERS:
                v[OTHERS.index(t) + 1] = 0.3
        out.append(v)
    return out


@pytest.fixture
def idx(tmp_path):
    i = Index("header", tmp_path, embed=fake_embed)
    i.add(chunk([Section("a.md", "", None, t) for t in OTHERS + [TARGET]], "header"))
    return i


def by_len(q, texts):  # fake reranker: shorter text scores higher
    return [1 / len(t) for t in texts]


def test_rrf_formula_and_weights():
    lists = {"dense": ["a", "b"], "sparse": ["b", "c"]}
    scores = dict(rrf(lists, {"dense": 0.7, "sparse": 0.3}, k=60))
    assert scores["b"] == pytest.approx(0.7 / 62 + 0.3 / 61)
    assert scores["a"] == pytest.approx(0.7 / 61) and scores["c"] == pytest.approx(0.3 / 62)
    assert [c for c, _ in rrf(lists, {"dense": 0.7, "sparse": 0.3})][0] == "b"  # found by both wins
    assert [c for c, _ in rrf(lists, {"dense": 0.0, "sparse": 1.0})][0] == "b"
    assert [c for c, _ in rrf({"dense": ["a", "b"]}, {"dense": 1.0})] == ["a", "b"]


def overlap(q, texts):  # fake reranker: share of query words in the text
    words = set(q.lower().split())
    return [len(words & set(t.lower().split())) / len(words) for t in texts]


def test_hybrid_finds_exact_token_dense_misses(idx):
    target = "a.md::header::0012"
    assert target not in [h.chunk_id for h in search(idx, "max_retries", "dense", rerank=None)]
    top = search(idx, "max_retries", "hybrid", rerank=overlap)[0]
    assert top.chunk_id == target and top.sparse_rank == 1 and top.dense_rank is None and top.text == TARGET


def test_sparse_only_hit_needs_rerank_or_even_weights(idx):
    # At 0.7/0.3 a sparse-only rank-1 hit (0.3/61) scores below dense rank 10 (0.7/70), so
    # without rerank it can't reach the top 5; at 0.5/0.5 it can.
    ids = lambda **kw: [h.chunk_id for h in search(idx, "max_retries", "hybrid", rerank=None, **kw)]
    assert "a.md::header::0012" not in ids()
    assert "a.md::header::0012" in ids(weights={"dense": 0.5, "sparse": 0.5})


def test_ranks_per_mode(idx):
    for h in search(idx, "max_retries deploying", "sparse", rerank=None):
        assert h.dense_rank is None and h.sparse_rank is not None
    for h in search(idx, "deploying", "dense", rerank=None):
        assert h.sparse_rank is None and h.dense_rank is not None


def test_rerank_orders_and_keeps_five(idx):
    hits = search(idx, "max_retries deploying builds", "hybrid", rerank=by_len)
    assert len(hits) == 5
    assert [h.rerank_score for h in hits] == sorted((h.rerank_score for h in hits), reverse=True)
    plain = search(idx, "max_retries deploying builds", "hybrid", rerank=None)
    assert all(h.rerank_score is None for h in plain)
    assert [h.rrf_score for h in plain] == sorted((h.rrf_score for h in plain), reverse=True)


def test_empty_index_and_no_bm25_match(tmp_path, idx):
    assert search(Index("header", tmp_path / "empty", embed=fake_embed), "anything") == []
    assert search(idx, "zzzunknownword", "sparse", rerank=None) == []


def test_bad_mode(idx):
    with pytest.raises(ValueError):
        search(idx, "q", "bm25")
