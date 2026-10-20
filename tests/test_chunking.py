from pathlib import Path

import pytest

from rag.chunking import chunk
from rag.ingest import Section, load

LONG = " ".join(f"word{i} max_retries default is {i}." for i in range(200))
SECS = [
    Section("a.md", "Intro", None, LONG),
    Section("a.md", "Config", 3, "Short config section."),
    Section("b.md", "", None, "Other doc."),
]


def test_ids_count_per_doc_and_are_stable():
    first, second = chunk(SECS, "fixed"), chunk(SECS, "fixed")
    a_ids = [c.chunk_id for c in first if c.doc_id == "a.md"]
    assert a_ids == [f"a.md::fixed::{i:04d}" for i in range(len(a_ids))]
    assert [c.chunk_id for c in first if c.doc_id == "b.md"] == ["b.md::fixed::0000"]
    assert [(c.chunk_id, c.content_hash) for c in first] == [(c.chunk_id, c.content_hash) for c in second]


@pytest.mark.parametrize("strategy", ["fixed", "header"])
def test_size_cap(strategy):
    chunks = chunk(SECS, strategy, size=300, overlap=50)
    assert len(chunks) > 3
    assert all(0 < c.char_count == len(c.text) <= 300 for c in chunks)


def test_fixed_overlap():
    c = [x for x in chunk(SECS, "fixed", size=300, overlap=50) if x.section_heading == "Intro"]
    assert all(a.text[-50:] == b.text[:50] for a, b in zip(c, c[1:]))


def test_header_keeps_heading_and_page():
    config = [c for c in chunk(SECS, "header") if c.section_heading == "Config"]
    assert len(config) == 1 and config[0].page == 3 and config[0].text == "Short config section."


def test_semantic_splits_at_topic_change():
    text = "Cats purr. Cats nap. Cats hunt. Rust compiles. Rust borrows. Rust is fast."
    calls = []

    def fake_embed(sents):
        calls.append(len(sents))
        return [[1.0, 0.0] if "Cats" in s else [0.0, 1.0] for s in sents]

    chunks = chunk([Section("c.md", "", None, text)], "semantic", embed=fake_embed)
    assert [c.text for c in chunks] == ["Cats purr. Cats nap. Cats hunt.", "Rust compiles. Rust borrows. Rust is fast."]
    assert calls == [6]  # one embed call per doc
    same = chunk([Section("c.md", "", None, text)], "semantic", embed=lambda xs: [[1.0, 0.0]] * len(xs))
    assert len(same) == 1


def test_bad_strategy_and_missing_embed():
    with pytest.raises(ValueError):
        chunk(SECS, "paragraph")
    with pytest.raises(ValueError):
        chunk(SECS, "semantic")


def test_runs_on_f1_fixture():
    secs = load(Path(__file__).parent / "fixtures" / "two_pages.pdf", "two_pages.pdf")
    for s in ("fixed", "header", "semantic"):
        chunks = chunk(secs, s, embed=lambda xs: [[1.0, float(i)] for i in range(len(xs))])
        assert [c.page for c in chunks] == [1, 2]
