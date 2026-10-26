from pathlib import Path

import httpx
import streamlit as st
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "dashboard" / "app.py")
CHUNK = {"chunk_id": "cors.md::header::0001", "doc_id": "cors.md", "section": "Use CORSMiddleware", "dense_rank": 2,
         "sparse_rank": 1, "rrf_score": 0.016, "rerank_score": 0.97, "text": "Import CORSMiddleware and add it."}
ANSWERED = {"answer": "Add CORSMiddleware [1].", "status": "answered",
            "citations": [{"ref": 1, "chunk_id": CHUNK["chunk_id"], "verified": None}],
            "confidence": {"retrieval": 0.97, "citation_coverage": 1.0, "completeness": 1.0, "composite": 0.99},
            "retrieved": [CHUNK], "abstention": None, "claims": [], "usage": []}
ABSTAINED = {**ANSWERED, "answer": None, "status": "abstained", "citations": [], "confidence": None,
             "abstention": {"found": "", "missing": "CORS setup", "suggested_docs": ["cors.md"]}}


def run(monkeypatch, by_mode):
    """by_mode: mode -> (status, json). Returns the app after asking one question."""
    monkeypatch.setattr(httpx, "post", lambda url, json, timeout: httpx.Response(
        by_mode[json["mode"]][0], json=by_mode[json["mode"]][1]))
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_input[0].input("How do I enable CORS?")
    return at.button[0].click().run()


def test_both_columns_render(monkeypatch):
    at = run(monkeypatch, {"hybrid": (200, ANSWERED), "dense": (200, ABSTAINED)})
    assert not at.exception
    assert [s.value for s in at.subheader] == ["Hybrid + rerank", "Dense-only"]
    assert "Add CORSMiddleware [1]." in [m.value for m in at.markdown]
    assert at.expander[0].label.startswith("[1] cors.md § Use CORSMiddleware")
    assert len(at.metric) == 4  # only the answered column has confidence tiles
    assert "CORS setup" in at.warning[0].value


def test_error_in_one_column(monkeypatch):
    at = run(monkeypatch, {"hybrid": (200, ANSWERED), "dense": (503, {"detail": "GEMINI_API_KEY is not set"})})
    assert "GEMINI_API_KEY is not set" in at.error[0].value
    assert len(at.metric) == 4  # the healthy column still rendered
