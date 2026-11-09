"""FR-18: HTTP API over the pipeline. Run: `uv run uvicorn rag.api:app`."""
import tempfile
import threading
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import openai
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field, model_validator

from rag.chunking import chunk
from rag.config import CONFIG, ROOT
from rag.generate import ask as answer
from rag.index import Index, embed
from rag.ingest import ingest_file
from rag.llm import llm
from rag.retrieve import cross_encoder

EXTS = {".md", ".txt", ".html", ".htm", ".pdf"}  # what ingest.load parses
MAX_BYTES = 10 * 1024 * 1024
DATA = ROOT / "data"  # FR-2 raw + processed copies
_write = threading.Lock()  # one ingest at a time; asks keep reading meanwhile


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = app.state  # tests preset idx/call/rerank with fakes
    if not hasattr(s, "idx"):
        s.idx = Index(CONFIG["chunking"]["strategy"])
        embed(["warm"]), cross_encoder("warm", ["warm"])  # load both models now, not on the first request
    s.idx.check_sync()
    s.call = getattr(s, "call", llm)
    s.rerank = getattr(s, "rerank", cross_encoder)
    yield


app = FastAPI(title="Hybrid RAG", version="0.1.0", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


class Weights(BaseModel):
    dense: float = Field(ge=0)
    sparse: float = Field(ge=0)

    @model_validator(mode="after")
    def _nonzero(self):
        if self.dense + self.sparse == 0:
            raise ValueError("weights must not both be 0")
        return self


class AskRequest(BaseModel):
    # Swagger otherwise pre-fills each field's minimum (top_k 1, weights 0/0); omitted fields use config.yaml.
    model_config = {"json_schema_extra": {"examples": [{"question": "How do I enable CORS?", "mode": "hybrid"}]}}
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    top_k: int | None = Field(None, ge=1, le=20)
    weights: Weights | None = None
    verify: bool = True   # false skips the judge call (dashboard speed, spec risk table)
    rerank: bool = True   # false + mode=dense is F6's "dense-only" baseline


class Citation(BaseModel):
    ref: int
    chunk_id: str | None
    verified: bool | None


class Confidence(BaseModel):
    retrieval: float
    citation_coverage: float
    completeness: float
    composite: float


class Retrieved(BaseModel):
    chunk_id: str
    doc_id: str
    section: str
    dense_rank: int | None
    sparse_rank: int | None
    rrf_score: float
    rerank_score: float | None
    text: str  # so the dashboard's citations can expand to the passage


class Abstention(BaseModel):
    found: str
    missing: str
    suggested_docs: list[str]


class Claim(BaseModel):
    text: str
    refs: list[int]
    supported: bool | None


class AskResponse(BaseModel):
    """The spec's /v1/ask JSON, plus claims (per-claim verdicts) and usage (per-query tokens, spec NFR)."""
    answer: str | None
    status: Literal["answered", "abstained"]
    citations: list[Citation]
    confidence: Confidence | None
    retrieved: list[Retrieved]
    abstention: Abstention | None
    claims: list[Claim]
    usage: list[dict]


class Document(BaseModel):
    doc_id: str
    chunks: int


class Documents(BaseModel):
    strategy: str
    documents: list[Document]


class IngestResponse(BaseModel):
    added: int
    duplicates: list[str]
    documents: list[Document]


@app.post("/v1/ask", response_model=AskResponse)
def ask(req: AskRequest):  # plain def: ask blocks on torch and HTTP, so FastAPI runs it in its threadpool
    s = app.state
    try:
        out = answer(s.idx, req.question, req.mode, req.weights.model_dump() if req.weights else None, req.top_k,
                     req.verify, s.rerank if req.rerank else None, s.call)
    except openai.OpenAIError as e:  # key not set, or the free tier still failing after the SDK's retries
        raise HTTPException(503, f"LLM provider error: {e}")
    got = s.idx.col.get(ids=[r["chunk_id"] for r in out["retrieved"]], include=["documents"])
    text = dict(zip(got["ids"], got["documents"]))  # Chroma doesn't keep request order
    out["retrieved"] = [{**r, "text": text[r["chunk_id"]]} for r in out["retrieved"]]
    return out


def _counts(idx: Index, doc_ids=None) -> list[Document]:
    metas = idx.col.get(include=["metadatas"])["metadatas"]
    n = Counter(m["doc_id"] for m in metas)
    return [Document(doc_id=d, chunks=n[d]) for d in sorted(doc_ids or n)]


@app.get("/v1/documents", response_model=Documents)
def documents():
    return Documents(strategy=app.state.idx.strategy, documents=_counts(app.state.idx))


# Swagger only draws a file picker for format: binary, which FastAPI's OpenAPI 3.1 output no longer sets.
_FILES = {"properties": {"files": {"type": "array", "items": {"type": "string", "format": "binary"}}}}


@app.post("/v1/ingest", response_model=IngestResponse,
          openapi_extra={"requestBody": {"content": {"multipart/form-data": {"schema": _FILES}}}})
def ingest(files: list[UploadFile]):
    for f in files:  # cheap checks on every file before any write
        if Path(f.filename or "").suffix.lower() not in EXTS:
            raise HTTPException(415, f"{f.filename}: unsupported file type (allowed: {', '.join(sorted(EXTS))})")
    # shortcut: the size cap applies after the upload is read; put a body limit in a proxy before exposing publicly.
    blobs = [(f.filename, f.file.read(MAX_BYTES + 1)) for f in files]
    for name, data in blobs:
        if len(data) > MAX_BYTES:
            raise HTTPException(413, f"{name}: larger than {MAX_BYTES // 2**20} MB")

    sections = []
    with _write:
        for name, data in blobs:  # parse all first: a bad file fails the batch before the index changes
            with tempfile.NamedTemporaryFile(suffix=Path(name).suffix) as tmp:
                tmp.write(data), tmp.flush()
                try:
                    sections += ingest_file(Path(tmp.name), name, DATA)
                except ValueError as e:  # unsafe doc_id (../x.md) or unparseable file
                    raise HTTPException(422, f"{name}: {e}".replace(tmp.name, name))
        idx, c = app.state.idx, CONFIG["chunking"]
        chunks = chunk(sections, idx.strategy, c["chunk_size"], c["overlap"],
                       embed=idx.embed if idx.strategy == "semantic" else None)
        r = idx.add(chunks)  # replaces any earlier upload of the same doc_id
    return IngestResponse(added=r["added"], duplicates=r["duplicates"],
                          documents=_counts(idx, {name for name, _ in blobs}))
