import hashlib

import pytest

from rag.chunking import chunk
from rag.index import Index, tokenize
from rag.ingest import Section


def fake_embed(texts):
    # Deterministic 16-dim vectors from word hashes: same text -> same vector, different text -> different.
    out = []
    for t in texts:
        v = [0.0] * 16
        for w in t.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 16] += 1
        out.append(v)
    return out


def chunks(doc_id, *texts, page=None):
    return chunk([Section(doc_id, f"Heading {i}", page, t) for i, t in enumerate(texts)], "header")


@pytest.fixture
def idx(tmp_path):
    return Index("header", tmp_path, embed=fake_embed)


def test_tokenize_keeps_identifiers_and_parts():
    toks = tokenize("Set the max_retries via app.get")
    assert {"max_retries", "max", "retries", "app.get", "app", "get", "set"} <= set(toks)
    assert "the" not in toks


def test_add_syncs_and_bm25_finds_exact_token(idx):
    res = idx.add(chunks("a.md", "Configure max_retries for the ingest worker", "Deploy builds to production slowly"))
    assert res == {"added": 2, "duplicates": []}
    assert idx.ids() == set(idx.bm25_ids) == {"a.md::header::0000", "a.md::header::0001"}
    docs, scores = idx.bm25.retrieve([tokenize("max_retries")], k=1, show_progress=False)
    assert idx.bm25_ids[docs[0][0]] == "a.md::header::0000" and scores[0][0] > 0


def test_dedup_against_store_and_within_batch(idx):
    idx.add(chunks("a.md", "Configure max_retries for the ingest worker"))
    same = ["Configure max_retries for the ingest worker", "Totally different text here", "Totally different text here"]
    res = idx.add(chunk([Section("b.md", "Heading 0", None, t) for t in same], "header"))
    assert res["added"] == 1
    assert res["duplicates"] == ["b.md::header::0000", "b.md::header::0002"]


def test_reingest_replaces_and_delete_clears_both(idx):
    idx.add(chunks("a.md", "First version of the doc", "Second section"))
    assert idx.add(chunks("a.md", "First version of the doc", "Second section"))["duplicates"] == []
    assert len(idx.ids()) == 2
    assert idx.delete("a.md") == 2
    assert idx.ids() == set(idx.bm25_ids) == set()
    idx.check_sync()


def test_page_none_omitted_and_cosine_space(idx):
    idx.add(chunks("a.md", "No page here") + chunks("p.pdf", "Paged text", page=3))
    metas = {m["doc_id"]: m for m in idx.col.get(include=["metadatas"])["metadatas"]}
    assert "page" not in metas["a.md"] and metas["p.pdf"]["page"] == 3
    assert idx.col.configuration_json["hnsw"]["space"] == "cosine"


def test_reload_from_disk(tmp_path):
    Index("header", tmp_path, embed=fake_embed).add(chunks("a.md", "Persist me please"))
    again = Index("header", tmp_path, embed=fake_embed)
    again.check_sync()
    assert again.bm25_ids == ["a.md::header::0000"]


def test_rejects_wrong_strategy(idx):
    with pytest.raises(ValueError):
        idx.add(chunk([Section("a.md", "", None, "x")], "fixed"))


def test_http_client_selected_by_environment(tmp_path, monkeypatch):
    import rag.index as module
    local = module.chromadb.PersistentClient(path=str(tmp_path / 'server'))
    calls = []
    def remote(**kwargs):
        calls.append(kwargs)
        return local
    monkeypatch.setenv('CHROMA_HOST', 'chroma')
    monkeypatch.setenv('CHROMA_PORT', '8123')
    monkeypatch.setattr(module.chromadb, 'HttpClient', remote)
    idx = Index('header', tmp_path / 'client', embed=fake_embed)
    idx.check_sync()
    assert calls == [{'host': 'chroma', 'port': 8123}]


def test_seed_existing_index_exits_successfully(monkeypatch, tmp_path):
    import runpy
    import sys
    import rag.index as module
    idx = Index('header', tmp_path, embed=fake_embed)
    idx.add(chunks('already.md', 'Existing indexed text'))
    monkeypatch.delenv('CHROMA_HOST', raising=False)
    monkeypatch.setattr(module, 'Index', lambda _: idx)
    monkeypatch.setattr(sys, 'argv', ['scripts/seed.py', 'header'])
    with pytest.raises(SystemExit) as result:
        runpy.run_path('scripts/seed.py', run_name='__main__')
    assert result.value.code == 0


def test_seed_waits_for_remote_heartbeat(monkeypatch, tmp_path):
    import contextlib
    import runpy
    import sys
    import time
    import urllib.error
    import urllib.request
    import rag.index as module
    idx = Index('header', tmp_path, embed=fake_embed)
    idx.add(chunks('already.md', 'Existing indexed text'))
    attempts, waits = [], []
    def heartbeat(url, timeout):
        attempts.append(url)
        if len(attempts) < 3:
            raise urllib.error.URLError('starting')
        return contextlib.nullcontext()
    monkeypatch.setenv('CHROMA_HOST', 'chroma')
    monkeypatch.setenv('CHROMA_PORT', '8123')
    monkeypatch.setattr(urllib.request, 'urlopen', heartbeat)
    monkeypatch.setattr(time, 'sleep', waits.append)
    monkeypatch.setattr(module, 'Index', lambda _: idx)
    monkeypatch.setattr(sys, 'argv', ['scripts/seed.py', 'header'])
    with pytest.raises(SystemExit) as result:
        runpy.run_path('scripts/seed.py', run_name='__main__')
    assert result.value.code == 0
    assert attempts == ['http://chroma:8123/api/v2/heartbeat'] * 3
    assert waits == [1, 1]
