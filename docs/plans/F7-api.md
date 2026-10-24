# F7 plan: API (FR-18)

Status: built 2026-10-24 · Spec: `docs/spec.md` § Endpoints · Uses: F1 `ingest_file`, F2 `chunk`, F3 `Index`, F5 `ask`


## Context
F1–F6 are done and pushed. Everything is callable from Python, but nothing serves it yet. F8 (dashboard) and F9 (compose) both need an HTTP API. The spec defines three endpoints and the `/v1/ask` response JSON (`docs/spec.md` § Endpoints).

## Files
- `src/rag/api.py` (new, about 100 lines): the FastAPI app, Pydantic models and three endpoints.
- `src/rag/index.py`: small fix to `_rebuild_bm25` (below).
- `tests/test_api.py` (new).
- No new dependencies: `fastapi`, `uvicorn`, `python-multipart` and `httpx` are already in `pyproject.toml`.

**Startup (lifespan).** Build `Index(CONFIG["chunking"]["strategy"])` and call `idx.check_sync()`, so the app fails fast if the index is out of sync. Warm both models with one call each (`embed(["warm"])` and `cross_encoder("warm", ["warm"])`), so the first request doesn't pay about 10 s of model loading. Store `idx`, `call=llm` and `rerank=cross_encoder` on `app.state`, but only if they aren't already set. That lets tests inject `Index(tmp, embed=fake_embed)`, a fake LLM and a fake reranker. Run with `uv run uvicorn rag.api:app`.

**`POST /v1/ask`** reuses `generate.ask` (`src/rag/generate.py:86`) unchanged.
- Request: `{question: str (1–2000 chars), mode: "hybrid"|"dense"|"sparse" = "hybrid", top_k: int 1–20 | None, weights: {dense: float≥0, sparse: float≥0} | None, verify: bool = true, rerank: bool = true}`.
  - `verify` comes from the spec's risk table: the dashboard sends `false`.
  - `rerank=false` is how the dashboard reproduces F6's "dense-only" baseline.
  - Weights that sum to 0 get a 422.
- Response model: exactly the spec's fields (`answer, status, citations[{ref, chunk_id, verified}], confidence{…}|null, retrieved[…], abstention{found, missing, suggested_docs}|null`).
  - It also carries the extras `ask` already returns: `retrieved[].doc_id/section/rrf_score`, `claims[]` (the F8 dashboard shows per-claim verdicts) and `usage[]` (the spec NFR "per-query token cost logged").
  - It's a superset of the spec, so spec clients still parse it.
- The handler is a plain `def`, not `async`, because `ask` blocks on torch and HTTP. FastAPI then runs it in its threadpool instead of stalling the event loop.
- If the free-tier provider still fails after the SDK's 5 retries (`openai.APIError`), return **503** with the provider message. A missing API key (raised as `KeyError`/`RuntimeError` from the `llm` client) also returns 503 ("generator not configured"). Never echo the key.

**`GET /v1/documents`** returns `{strategy, documents: [{doc_id, chunks}]}`, sorted by doc_id. It's built from one `idx.col.get(include=["metadatas"])` call, grouped by `doc_id`.

**`POST /v1/ingest`** (multipart, `files: list[UploadFile]`). This is the trust boundary.
1. Validate everything before writing anything:
   - The extension must be in `.md .txt .html .htm .pdf`, otherwise **415**.
   - Each file is at most 10 MB, otherwise **413**. `shortcut: the size cap comes after the upload is read; put a body limit in the proxy if exposed publicly.`
   - The upload name becomes the `doc_id`. `ingest._safe_path` rejects `..` and absolute paths; a rejected name gets a **422**.
2. Save each upload to a temp file with the same suffix, then run `ingest_file(tmp, doc_id, ROOT / "data")`. That copies it to `data/raw/` and `data/processed/` (FR-2). Parse errors such as an encrypted PDF raise `ValueError`, which becomes a **422** naming the file. All files are parsed before any index write, so a bad file in a batch leaves the index untouched.
3. Under a `threading.Lock` (one writer at a time), run `chunk(...)` with the config size, overlap and strategy (`embed` only for semantic, the same line as `scripts/seed.py`), then `idx.add(chunks)`. Re-uploading a doc_id replaces it, because `Index.add` already deletes by doc_id.
4. Response: `{added, duplicates, documents: [{doc_id, chunks}]}`, matching the spec's "chunks added and duplicates skipped".

**Fix in `index.py`: safe reads during ingest.** `_rebuild_bm25` currently sets `self.bm25_ids`, then `self.bm25 = None`, then rebuilds. An `/v1/ask` running in another thread can read the half-built state and crash with a 500. The fix: build into local variables, then assign both in one statement (`self.bm25, self.bm25_ids = new, ids`). `shortcut: a Chroma query during a write can still see the old or new doc set (not torn); add an RW lock only if that ever shows up.`

**Not building:** auth or rate limiting (the spec has none; the demo runs locally, so add an API key header before any public deploy), a DELETE endpoint (not in the spec), streaming answers, async LLM calls, and CORS (the Streamlit dashboard calls the API server-side).

**Tests (`tests/test_api.py`, no network and no real models).** They use `TestClient`, an `Index(tmp, embed=fake_embed)` (the existing helper in `tests/test_index.py`), a fake `call` and a fake `rerank`.
1. Ingest a `.md` file, and `/v1/documents` lists it with its chunk count. Re-uploading it replaces it, so the count is unchanged.
2. A `.docx` gets 415, a `../x.md` filename gets 422, and the index is unchanged after a mixed batch with one bad file.
3. `/v1/ask` with the fake LLM returns the spec's fields, and `status` is `answered`.
4. `/v1/ask` with `verify=false` makes no judge call. A bad `mode` returns 422.
5. The provider raising `openai.APIError` gives 503.

**Done when:**
- `uv run pytest` is green.
- `uv run uvicorn rag.api:app` starts against the seeded `.index/`.
- Manual check: `curl -X POST localhost:8000/v1/ask -d '{"question":"How do I enable CORS?"}'` returns a cited answer.
- `/docs` shows the OpenAPI page.
- Uploading one sample `.md` through `/docs` works.


## Deviations found while building
1. **The missing API key raises `openai.OpenAIError` (from `llm._client`), not a `KeyError`/`RuntimeError`.** The API then catches one error type for "provider down" and "key not set". Catching `RuntimeError` would also have turned torch errors into 503s.
2. **The BM25 fix needed more than a tuple assignment.** `sparse()` read `idx.bm25` and then `idx.bm25_ids` separately, so it could still straddle a swap. `Index` now keeps one `sparse = (bm25, ids)` tuple, and `sparse()` reads it once. `bm25`/`bm25_ids` remain as read-only properties, so other callers are unchanged.
3. `DATA` (where uploads are copied) is a module constant, so tests point it at a temp dir instead of the real `data/`.

## Result
- **47 tests pass** (5 new in `tests/test_api.py`).
- Against the seeded header index, uvicorn starts, `/v1/documents` lists 117 docs / 1,517 chunks, and "How do I enable CORS?" is answered in about 3 s with 2 verified citations (composite 0.99).
- `/docs` returns 200.
- Re-uploading `tutorial/cors.md` replaces it (11 chunks, index still 1,517 and in sync), and a `.docx` gets 415.
