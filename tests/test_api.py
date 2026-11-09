import openai
import pytest
from fastapi.testclient import TestClient

import rag.api as api
from rag.index import Index
from test_generate import Fake
from test_index import fake_embed

MD = b"# CORS\n\nUse CORSMiddleware to allow other origins.\n\n# Testing\n\nUse TestClient with a with block.\n"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DATA", tmp_path / "data")
    s = api.app.state
    s.idx, s.call, s.rerank = Index("header", tmp_path, embed=fake_embed), Fake("CORSMiddleware is true to the docs [1]."), \
        lambda q, texts: [0.9] * len(texts)
    with TestClient(api.app) as c:
        yield c
    for k in ("idx", "call", "rerank"):
        delattr(s, k)


def upload(c, *files):
    return c.post("/v1/ingest", files=[("files", f) for f in files])


def test_ingest_lists_and_replaces(client):
    r = upload(client, ("cors.md", MD))
    assert r.status_code == 200 and r.json()["added"] == 2
    docs = client.get("/v1/documents").json()
    assert docs == {"strategy": "header", "documents": [{"doc_id": "cors.md", "chunks": 2}]}
    upload(client, ("cors.md", MD))  # re-upload replaces, doesn't double
    assert client.get("/v1/documents").json() == docs


def test_ingest_rejects_bad_files_before_writing(client):
    assert upload(client, ("a.docx", b"x")).status_code == 415
    assert upload(client, ("ok.md", MD), ("../x.md", MD)).status_code == 422
    assert upload(client, ("big.md", b"x" * (api.MAX_BYTES + 1))).status_code == 413
    assert client.get("/v1/documents").json()["documents"] == []  # the good file in the bad batch wasn't indexed


def test_ask_returns_spec_fields(client):
    upload(client, ("cors.md", MD))
    r = client.post("/v1/ask", json={"question": "How do I allow other origins?"})
    body = r.json()
    assert r.status_code == 200 and body["status"] == "answered"
    assert {"answer", "status", "citations", "confidence", "retrieved", "abstention"} <= body.keys()
    assert body["citations"][0] == {"ref": 1, "chunk_id": body["retrieved"][0]["chunk_id"], "verified": True}
    assert "CORSMiddleware" in body["retrieved"][0]["text"]


def test_ask_verify_false_skips_judge_and_validates(client):
    upload(client, ("cors.md", MD))
    assert client.post("/v1/ask", json={"question": "cors?", "verify": False}).status_code == 200
    assert [role for role, _ in api.app.state.call.calls] == ["generator"]
    assert client.post("/v1/ask", json={"question": "cors?", "mode": "nope"}).status_code == 422
    assert client.post("/v1/ask", json={"question": "cors?", "weights": {"dense": 0, "sparse": 0}}).status_code == 422


def test_ask_provider_error_is_503(client):
    upload(client, ("cors.md", MD))

    def down(*a):
        raise openai.OpenAIError("GEMINI_API_KEY is not set")
    api.app.state.call = down
    r = client.post("/v1/ask", json={"question": "cors?"})
    assert r.status_code == 503 and "GEMINI_API_KEY" in r.json()["detail"]


def test_docs_page_gets_a_file_picker_for_ingest():
    schema = api.app.openapi()["paths"]["/v1/ingest"]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"]
    assert schema["properties"]["files"]["items"]["format"] == "binary"
