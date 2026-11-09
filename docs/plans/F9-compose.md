# F9 plan: Packaging + seed (FR-20)

Status: built and verified 2026-11-09 · Spec: `docs/spec.md` FR-20, goal "one command and a seed script", reviewer persona · Uses: F3 `Index`, `scripts/seed.py`, F7 API, F8 dashboard

## Context
A reviewer should get the whole system running with `docker compose up`, and then be able to ask questions in the dashboard. Today it runs only from a local `uv` checkout, with an embedded Chroma in `.index/`. The spec wants three services (API, ChromaDB, frontend) and a seed script that indexes the sample corpus.

## Files
- `Dockerfile` (new): one image for the API, the dashboard and the seed step.
- `docker-compose.yml` (new): the `chroma`, `seed`, `api` and `dashboard` services.
- `.dockerignore` (new). It keeps `.env`, `.venv`, `.index`, `.cache` and `.git` out of the image, so **API keys never get baked into the image**.
- `src/rag/index.py`: use a Chroma `HttpClient` when `CHROMA_HOST` is set, and the current `PersistentClient` otherwise.
- `pyproject.toml` + `uv.lock`: install CPU-only torch on Linux (below).
- `tests/test_index.py`: one test that `CHROMA_HOST` selects the HTTP client.

## Services
| Service | Image | What it does |
|---|---|---|
| `chroma` | `chromadb/chroma:1.5.9` (same version as the locked client; tag checked to exist) | Vector store, with data in the `chroma` volume. Not published to the host. |
| `seed` | ours | `python scripts/seed.py` runs once, then exits. It already skips if the index is built, so later `up`s cost nothing. |
| `api` | ours | `uvicorn rag.api:app --host 0.0.0.0`, on port **8000**. It waits for `seed` to **complete successfully** (`depends_on: condition: service_completed_successfully`). |
| `dashboard` | ours | `streamlit run dashboard/app.py`, on port **8501**, with `RAG_API_URL=http://api:8000`. It waits for the api healthcheck. |

- **Why `seed` is its own one-shot service and not `docker compose run api python scripts/seed.py`.** The API loads BM25 into memory at startup. If seeding ran next to an already-running API, the API would keep an empty BM25 and silently answer with dense results only. With `api` waiting for `seed`, `docker compose up` is the only command a reviewer needs. The seed script still works on its own, as the spec asks.
- **The BM25 files** (`.index/bm25/`) live in an `index` volume shared by `seed` and `api`. Chroma's data lives in the `chroma` volume. Startup checks the chunk IDs in both stores. If Chroma is populated and the BM25 files are absent, the existing Index constructor rebuilds BM25 from Chroma. A stale, mismatched BM25 file fails the sync check. Removing volumes with `docker compose down -v` deletes all container data and should only be used for a deliberate reset.
- **API keys:** `api` reads `.env` through `env_file` (`required: false`). Without keys, the stack still starts and `/v1/documents` works. `/v1/ask` returns the 503 "GEMINI_API_KEY is not set" from F7, and the dashboard shows it.
- **Healthcheck:** `api` polls `GET /v1/documents` with the image's Python (slim images don't ship curl).

## Image (`Dockerfile`)
- `python:3.11-slim`, with the `uv` binary copied in from `ghcr.io/astral-sh/uv`.
- `uv sync --frozen --no-dev` runs as a layer of its own, before the source is copied, so code changes don't reinstall dependencies.
- **CPU-only torch** (stack discrepancy #6 in the master plan). PyPI's Linux x86 torch pulls in several GB of CUDA libraries. Following uv's PyTorch guide, add `torch` as a direct dependency with a `[tool.uv.sources]` entry pointing at the `https://download.pytorch.org/whl/cpu` index, **for Linux only** (`marker = "sys_platform == 'linux'"`). macOS keeps the PyPI wheel, so local dev doesn't change.
- **Models baked in at build time:** one `python -c` step loads `BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2` into `HF_HOME=/models`. The container then needs no download at startup, and works offline apart from the LLM calls.
- `data/sample/` (the corpus) is copied into the image, so `seed` needs no bind mount.

## `index.py` change
```python
host = os.environ.get("CHROMA_HOST")  # set by compose; local runs keep the embedded store
client = chromadb.HttpClient(host=host, port=int(os.environ.get("CHROMA_PORT", "8000"))) if host \
    else chromadb.PersistentClient(path=str(root / "chroma"))
```
This removes the F3 `shortcut:` comment about it. The host is a deployment setting, not a pipeline setting, so it goes in an env var, not `config.yaml`.

## Not building
- GPU images beyond CPU inference.
- GPU images.
- A published image or registry push.
- Reverse proxy or TLS.
- Auth (spec non-goal).

## Tests
- `tests/test_index.py`: with `CHROMA_HOST` set, `Index` builds an `HttpClient`. This is checked with chromadb's client class monkeypatched, so no server is needed.
- The compose stack itself is a manual check (below). Docker and image builds don't belong in `pytest`.

## Done when
- `uv run pytest` is green, and `uv lock` resolves with macOS still on the PyPI torch.
- On this Mac, `docker compose up --build` builds, seeds 1,517 header chunks and starts all services.
- `curl -X POST localhost:8000/v1/ask` answers "How do I enable CORS?" with citations.
- The dashboard on `localhost:8501` shows both columns.
- A second `docker compose up` skips seeding.
- The image size is reported.

## Implementation decisions (2026-10-27)
- Raw uploads, processed copies and the LLM cache also get named volumes: retaining raw copies is required by FR-2 and retaining the cache saves free quota.
- The seed waits for Chroma's HTTP heartbeat (bounded retries), then checks index synchronization when skipping an existing corpus.
- Fixed seed's existing-index path to exit 0 rather than `sys.exit(message)` (exit 1), which would prevent the API starting on subsequent runs.
- CPU torch is configured using uv's official guide: https://docs.astral.sh/uv/guides/integration/pytorch/ . The lock resolves both Linux architectures to CPU wheels and removes CUDA dependencies.
- Published ports bind to localhost. The Chroma server stays internal.

## Run locally
```sh
# Put GEMINI_API_KEY and GROQ_API_KEY in .env first (free tiers).
docker compose up --build
# Dashboard: http://localhost:8501 ; API docs: http://localhost:8000/docs
# If a local API already uses port 8000:
RAG_API_PORT=8765 docker compose up --build
# Stop without losing documents, uploaded originals or cached answers:
docker compose down
```
The seed and API share BM25 files. Use one API worker; separate processes do not automatically reload BM25 after another process writes it. Use the API upload endpoint for live updates.

- During the Mac Docker smoke test, the default inference thread count saturated all 10 Docker cores and made seeding slow. Compose now sets `OMP_NUM_THREADS=2` and `MKL_NUM_THREADS=2` for seed and API.
- Smoke-test API port is 8765 because the user's local server already occupies 8000. `RAG_API_PORT` and `RAG_DASHBOARD_PORT` can override the standard ports.

## Results (2026-10-27, Docker Desktop on Apple Silicon)
- 52 tests pass; `uv lock --check`, `git diff --check` and `docker compose config --quiet` pass.
- Image builds on Linux arm64, size 1,103,489,369 bytes (about 1.1 GB). PyTorch reports `2.14.1+cpu`, CUDA `None`. The CPU lock removes NVIDIA dependencies while retaining PyPI torch on macOS.
- With `--network none`, the image loads both models, embeds a 384-dimensional vector and reranks successfully. `/app/.env` is absent.
- Fresh seed: 117 documents, 1,658 candidate chunks, 1,517 stored and 141 duplicates skipped, 217 seconds with two threads. First-time CPU seeding is substantially slower than local Apple acceleration.
- API: CORS max_age question answers **600 seconds** with a verified citation, 34.38 s end to end; Kafka question abstains without LLM calls in 1.48 s. The verified request exceeds the 8 s latency target; this smoke test does not isolate CPU time from provider time.
- Dashboard health returns `ok`; AppTest against the Docker API renders both columns, eight confidence tiles and three citation expanders.
- `docker compose down` followed by `up` preserves volumes: seed exits successfully with `already indexed (1517 chunks)` and API/dashboard become healthy again.
- After restart, raw and processed corpus files are retained, both model responses are cache hits, and the repeated verified answer takes 1.43 s.
- Test stack uses API http://localhost:8765 and dashboard http://localhost:8501 because the user's existing local API holds port 8000. All code remains uncommitted.
- Not tested: Linux x86_64 runtime (its CPU wheel resolves), or browser visual layout. Authentication/TLS remain outside this local reviewer stack.

## Re-verification (2026-11-09, before committing)
- 52 tests pass; `uv lock --check` and `docker compose config --quiet` pass.
- A fresh compose project with empty volumes went from `up` to a healthy API in 544 s, 254 s of it seeding (117 docs, 1,517 stored, 141 duplicates skipped).
- "How do I enable CORS?" answered in 4.7 s with 2 verified citations (composite 0.99). A Kafka question abstained. Dashboard health returned ok. `/app/.env` is absent from the image.
- A second `up` on the same volumes skipped seeding and served all 1,517 chunks.
