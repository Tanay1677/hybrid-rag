# Hybrid-Search RAG over Technical Docs

A question-answering service over the FastAPI documentation (117 files, 1,517 chunks). It combines dense vectors and BM25, reranks with a cross-encoder, cites every claim with `[n]`, checks those citations with a second LLM, and abstains when it can't back up an answer.

## Results

Measured on a 50-question golden set: 20 lookup, 12 multi-hop, 10 with no answer in the docs, and 8 ambiguous. The baseline is dense-only retrieval with no rerank.

| Metric | Dense-only | Hybrid + rerank | Target | |
|---|---|---|---|---|
| Faithfulness | 0.961 | **0.991** | ≥ 0.90 | met |
| Citation accuracy | 0.986 | **1.000** | ≥ 0.90 | met |
| Correctness (1–5, LLM judge) | 4.23 | **4.45** | ≥ 4.0 | met |
| Abstention accuracy | 1.00 | 1.00 | ≥ 0.80 | met |
| False abstention rate | 0.05 | 0.05 | report | |
| MRR | 0.670 | **0.745** | report | |
| Recall@5 | 0.762 | 0.762 | ≥ 0.85 | **missed** |
| Median latency, with citation check | 3.5 s | 7.2 s | p95 < 8 s | not measurable |

**What this shows**
- Hybrid + rerank beats dense-only on faithfulness, citation accuracy, correctness and ranking (MRR).
- **It does not beat dense-only on recall@5. They tie, and both miss the target.** Lookups reach 0.95. Multi-hop (0.625) and ambiguous (0.50) questions pull the average down, because their second gold section often doesn't reach the top 5.
- Reranking improves order more than coverage: hybrid has the same recall with or without it, while MRR goes from 0.667 to 0.745.

**How far to trust these numbers**
- The golden set was written with AI assistance alongside the system it tests, and nobody independently reviewed it. Treat the scores as indicative. A grep did confirm that none of the 10 no-answer topics is covered in the docs.
- 20 claim–citation pairs were hand-labelled blind and agreed with the LLM judge on 20 of 20. Six of those were deliberately mismatched passages, so this shows the judge rejects passages on the wrong topic. It doesn't show that it catches subtle partial support.
- p95 latency can't be measured honestly on free tiers: rate-limit waits inflate it (195 s dense, 23 s hybrid in the raw report).
- Retrieval was deliberately not tuned against this set, because tuning on the test set would inflate the score.

Full tables: [`eval/reports/`](eval/reports/). Method and raw findings: [`docs/plans/F6-eval.md`](docs/plans/F6-eval.md).

### Other experiments (retrieval metrics, hybrid + rerank)

| Chunking | Recall@5 | MRR |
|---|---|---|
| Fixed-size | 0.725 | 0.732 |
| **Header-aware (default)** | 0.762 | 0.745 |
| Semantic | 0.762 | 0.758 |

- **Fusion weights:** with rerank on, 0.5/0.5, 0.7/0.3 and 0.9/0.1 give identical results. Without rerank, 0.5/0.5 hurts ambiguous recall (0.31 vs 0.56). The default is 0.7/0.3.
- **Abstain threshold:** 0.40 to 0.55 tie for best. The default is 0.50.
- **Cost:** $0 on free tiers. The Exp 1 generation runs used about 93K Gemini and 46K Groq tokens.

## Run it

You need Docker and two free API keys, from [Google AI Studio](https://aistudio.google.com/apikey) and [Groq](https://console.groq.com/keys).

```sh
cp .env.example .env      # then fill in GEMINI_API_KEY and GROQ_API_KEY
docker compose up --build
```

- Dashboard: http://localhost:8501
- API docs: http://localhost:8000/docs

The first start indexes the corpus on CPU. After the image is built, it took about 9 minutes on an Apple Silicon Mac. Later starts skip seeding and took about 15 seconds. `docker compose down` keeps your data; add `-v` to wipe it. If port 8000 is taken, use `RAG_API_PORT=8765 docker compose up`.

Without keys the stack still starts, and `/v1/ask` returns a 503 naming the missing key.

### Without Docker

Needs [uv](https://docs.astral.sh/uv/) and Python 3.11.

```sh
uv sync
uv run python scripts/seed.py
uv run uvicorn rag.api:app                # API on :8000
uv run streamlit run dashboard/app.py     # dashboard on :8501
uv run pytest                             # no network or API keys needed
```

## API

```sh
curl -X POST localhost:8000/v1/ask -H 'content-type: application/json' \
  -d '{"question": "How do I enable CORS?"}'
```

| Endpoint | Does |
|---|---|
| `POST /v1/ask` | Answers a question. Optional: `mode` (`hybrid`, `dense`, `sparse`), `top_k`, `weights`, `verify`, `rerank`. |
| `GET /v1/documents` | Lists indexed documents with chunk counts. |
| `POST /v1/ingest` | Uploads `.md`, `.txt`, `.html` or `.pdf` files, up to 10 MB each. Re-uploading a file replaces it. |

## How it works

```mermaid
flowchart LR
  Q[Question] --> D[Dense: Chroma + bge-small]
  Q --> S[BM25 with identifier-aware tokens]
  D --> F[Weighted RRF]
  S --> F
  F --> R[Cross-encoder rerank, keep 5]
  R --> G[Gemini Flash-Lite: answer with citations]
  G --> J[gpt-oss judge: one batched check]
  J --> C{Confidence ≥ 0.5?}
  C -->|yes| A[Cited answer]
  C -->|no| B[Abstain, suggest docs]
```

- **BM25 keeps identifiers whole.** `max_retries` and `app.get` are indexed as complete tokens and as their parts, which is where keyword search earns its place in technical docs.
- **The judge is a different model family from the generator,** so it isn't grading its own writing. All of an answer's claims go in one call, to limit latency and cost.
- **Confidence** combines retrieval score (0.4), citation coverage (0.4) and completeness (0.2).
- **Every pipeline setting** is in [`config.yaml`](config.yaml), so eval runs are reproducible.
- LLM responses are cached on disk by prompt hash, so re-running an eval costs no quota.

| Path | Contents |
|---|---|
| `src/rag/` | `ingest`, `chunking`, `index`, `retrieve`, `llm`, `generate`, `evaluate`, `api` |
| `dashboard/app.py` | Hybrid vs dense-only, side by side |
| `eval/` | Golden set, raw results, reports |
| `docs/plans/` | One design doc per feature, including what changed while building it |

## Differences from the original spec

| Spec | Built | Why |
|---|---|---|
| GPT-4o or Claude generator and judge | Gemini Flash-Lite and Groq `gpt-oss-120b` | Free tiers only |
| `text-embedding-3-small` | Local `bge-small-en-v1.5` | No API key or cost |
| `rank_bm25` | `bm25s` | Maintained, and faster |
| Dedup at cosine > 0.95 | 0.98 | bge-small scores neighbouring chunks above 0.95 |
| Generation metrics per chunker | Retrieval metrics only | Saves free-tier quota |

## Limitations

- No authentication or rate limiting (a non-goal in the spec). The compose file binds ports to localhost; don't expose it publicly as it stands.
- One API worker only. BM25 lives in memory, so a second process wouldn't see another's uploads.
- BM25 is fully rebuilt on every write, which is fine for a few thousand chunks.
- PDFs get no heading detection, and scanned PDFs aren't supported.
- Only tested on Apple Silicon (Linux arm64 containers). The Linux x86_64 dependencies resolve, but that image hasn't been run.
