# Spec: Hybrid-Search RAG over Internal Docs

Oct 20, 2026 · Tanay

> **Status note:** this is the original proposal. The README lists where the build differs, including the models and embeddings, under "Differences from the original spec".

## Overview

A RAG service that answers questions over an internal documentation corpus using hybrid retrieval (dense vectors + BM25), cross-encoder reranking, and LLM-verified inline citations, built in 14 days. Scope follows Project 6 of the *15 AI Engineering Projects* guide.

**Problem.** Technical docs are full of exact tokens (function names, config keys, error codes) that dense-only retrieval misses. LLM answers without verified citations can't be trusted, and a confident wrong answer is worse than none.

**Goals**

- Answer single-turn questions from the corpus with `[n]` citations, each checked by an LLM judge.
- Beat dense-only retrieval on a 50+ question golden set, with published numbers for retrieval recall, faithfulness and citation accuracy.
- Abstain when retrieval confidence is low, and point the user to the documents worth checking.
- Ship as a docker-compose stack a reviewer can start with one command and a seed script.

**Non-goals**

- Authentication, multi-tenancy or per-document permissions.
- Live sync with Confluence, Notion or Drive (file upload and a local folder only).
- Fine-tuning embedding or generation models.
- Multi-turn chat memory.

## Users and use cases

Three kinds of user, and five question types the system must handle. Each question type maps to a slice of the golden eval set.

| User | Wants to | Example | What it tests |
| --- | --- | --- | --- |
| Engineer | Look up an exact value | "What is the default for `max_retries` in the ingest worker?" | BM25 catching exact tokens |
| New hire | Understand a concept | "How does a build get promoted to production?" | Dense retrieval on paraphrase |
| Engineer | Combine two docs | "Which service owns the queue that the billing job writes to?" | Multi-hop retrieval |
| Anyone | Ask about something not in the docs | "What's our policy on GPU quotas?" | Abstaining without hallucinating |
| Anyone | Ask a vague question | "How do I deploy?" (several services qualify) | Surfacing ambiguity |
| Maintainer | Add or list documents | `POST /v1/ingest`, `GET /v1/documents` | Ingestion and index sync |
| Reviewer | Judge the build in minutes | Run `docker compose up`, toggle hybrid vs dense-only | Seed corpus and dashboard |

Example questions are placeholders until the corpus is chosen (see Open questions).

## Requirements

Twenty MVP requirements cover the full guide; five stretch items go in only if the MVP lands by Day 12.

| ID | Area | Requirement | Priority |
| --- | --- | --- | --- |
| FR-1 | Ingestion | Load .md, .txt, .html and .pdf; normalize to plaintext with metadata (source file, section heading, page number) | MVP |
| FR-2 | Ingestion | Keep raw and processed copies so the corpus can be re-indexed without re-uploading | MVP |
| FR-3 | Chunking | Three switchable strategies: fixed-size with overlap, header-aware recursive, semantic (split on embedding-similarity drops); record the strategy on each chunk | MVP |
| FR-4 | Indexing | Embed chunks with text-embedding-3-small; store in ChromaDB with source, chunk index, heading, strategy and character count | MVP |
| FR-5 | Indexing | Build a BM25 index over the same chunk IDs; both indexes stay in sync on every insert and delete | MVP |
| FR-6 | Indexing | Skip near-duplicate chunks (cosine > 0.95 against existing chunks) and log them | MVP |
| FR-7 | Retrieval | Dense retrieval, top-k = 10 by cosine similarity | MVP |
| FR-8 | Retrieval | Sparse BM25 retrieval, top-k = 10 | MVP |
| FR-9 | Retrieval | Weighted Reciprocal Rank Fusion, default 0.7 dense / 0.3 sparse, configurable per request | MVP |
| FR-10 | Retrieval | Cross-encoder rerank of the top 20 fused candidates; keep the top 5 | MVP |
| FR-11 | Generation | Grounded prompt: numbered context blocks, `[n]` citations required, explicit "not enough information" statement when context falls short | MVP |
| FR-12 | Generation | Verify each claim–citation pair with an LLM judge; flag unsupported citations in the response | MVP |
| FR-13 | Generation | Composite confidence from retrieval confidence, citation coverage and answer completeness, each returned separately too | MVP |
| FR-14 | Generation | Below the confidence threshold, return a structured abstention: what was found, what wasn't, which docs to check | MVP |
| FR-15 | Evaluation | Golden set of 50+ hand-written Q&A pairs tied to source sections | MVP |
| FR-16 | Evaluation | Automated metrics on every pipeline change (see Evaluation) | MVP |
| FR-17 | Evaluation | Chunking-strategy comparison report across all three strategies | MVP |
| FR-18 | Serving | FastAPI service with `/v1/ask`, `/v1/documents`, `/v1/ingest` and OpenAPI docs | MVP |
| FR-19 | Serving | Dashboard: answer with clickable citations, ranked chunks, confidence breakdown, hybrid vs dense-only side by side | MVP |
| FR-20 | Serving | docker-compose (API, ChromaDB, frontend) plus a seed script that indexes a sample corpus | MVP |
| S-1 | Stretch | Incremental re-index by file content hash | Stretch |
| S-2 | Stretch | Query rewriting or HyDE before retrieval | Stretch |
| S-3 | Stretch | Streamed answers over server-sent events | Stretch |
| S-4 | Stretch | Qdrant behind the same vector-store interface | Stretch |
| S-5 | Stretch | CI gate that fails a PR when faithfulness drops more than 2 points | Stretch |

**Fusion score.** For each chunk d, summed over the dense and sparse lists it appears in (w = list weight, rank starts at 1, k = 60 by convention):

$$
\mathrm{RRF}(d) = \sum_{i \in \{\text{dense},\,\text{sparse}\}} \frac{w_i}{k + \mathrm{rank}_i(d)}
$$

**Non-functional targets (proposed, revisit after the first baseline):** p95 latency for `/v1/ask` under 8 s including citation verification; per-query token cost logged; every pipeline setting (chunker, k, weights, threshold) in one config file so eval runs are reproducible.

## Architecture

Ingestion writes every chunk once, by `chunk_id`, into both a vector store and a BM25 index; each query searches both, fuses and reranks, then verifies citations before deciding to answer or abstain.

```mermaid
flowchart TB
  subgraph Ingestion["Ingestion · POST /v1/ingest or seed script"]
    L["Load + normalize<br/>md, txt, html, pdf"] --> C["Chunk<br/>3 strategies"] --> D["Deduplicate<br/>skip cosine > 0.95"] --> E["Embed + index<br/>writes both stores"]
  end
  E --> CH[("ChromaDB<br/>vectors + chunk metadata")]
  E --> BM[("BM25 index<br/>keyed by the same chunk_id")]
  subgraph Query["Query · POST /v1/ask (API or dashboard)"]
    Q["Question<br/>single turn"] --> DS["Dense search<br/>top 10 by cosine"]
    Q --> SS["Sparse search<br/>BM25 top 10, exact terms"]
    DS --> F["Fuse (RRF)<br/>weights 0.7 / 0.3"]
    SS --> F
    F --> R["Rerank<br/>top 20, keep 5"] --> G["Generate<br/>cites chunks as [n]"] --> V["Verify citations<br/>LLM judge per claim"]
    V --> K{"Confident?"}
    K -- yes --> A["Return answer<br/>verified [n] + confidence"]
    K -- no --> X["Abstain<br/>found, missing, where to look"]
  end
  CH --> DS
  BM --> SS
```

The confidence gate combines retrieval confidence, citation coverage and completeness (FR-13). The dashboard calls the same `/v1/ask` endpoint with `mode` set to compare hybrid and dense-only.

## Tech stack, data model and API

The stack is the guide's, with the reranker, judge and frontend picked so the whole system runs from one compose file.

| Component | Choice | Why |
| --- | --- | --- |
| Language | Python 3.11+ | Ecosystem standard |
| Embeddings | OpenAI text-embedding-3-small | Cheap, strong quality |
| Vector store | ChromaDB (Qdrant as stretch S-4) | File-based or containerized |
| Sparse search | BM25 via `rank_bm25` | Exact keyword matches |
| Reranker | Small open cross-encoder (e.g. an MS MARCO MiniLM model), LLM-as-judge as fallback | Runs on CPU, no extra API cost |
| Generator | GPT-4o or Claude Sonnet | Strong grounding and citation |
| Citation judge | Same provider, smaller model | Many cheap per-claim calls |
| Chunking | LangChain text splitters + custom semantic splitter | Configurable size and overlap |
| API | FastAPI | Async, OpenAPI docs built in |
| Dashboard | Streamlit | Fastest to a working UI; React only if time allows |
| Packaging | Docker + docker-compose | One-command reviewer setup |

**Chunk record** (stored in ChromaDB metadata; BM25 index keyed by the same `chunk_id`):

```json
{
  "chunk_id": "deploy-guide.md::header::0007",
  "doc_id": "deploy-guide.md",
  "chunk_index": 7,
  "section_heading": "Promoting a build",
  "page": null,
  "strategy": "header",
  "char_count": 1184,
  "content_hash": "sha256:…"
}
```

**Endpoints**

| Method | Path | Does |
| --- | --- | --- |
| POST | `/v1/ask` | Answer a question; body `{question, mode: hybrid \| dense \| sparse, top_k?, weights?}` |
| GET | `/v1/documents` | List indexed documents with chunk counts and strategy |
| POST | `/v1/ingest` | Upload files; returns chunks added and duplicates skipped |

**`/v1/ask` response**

```json
{
  "answer": "Builds are promoted after the staging smoke tests pass [1][2].",
  "status": "answered",
  "citations": [
    {"ref": 1, "chunk_id": "deploy-guide.md::header::0007", "verified": true},
    {"ref": 2, "chunk_id": "ci.md::header::0003", "verified": false}
  ],
  "confidence": {"retrieval": 0.82, "citation_coverage": 0.5, "completeness": 0.9, "composite": 0.74},
  "retrieved": [{"chunk_id": "deploy-guide.md::header::0007", "dense_rank": 1, "sparse_rank": 3, "rerank_score": 0.91}],
  "abstention": null
}
```

When `status` is `"abstained"`, `answer` is null and `abstention` holds `{found, missing, suggested_docs}`. Values above are illustrative.

## Evaluation and success metrics

The project succeeds when hybrid + rerank beats dense-only on retrieval recall and faithfulness on a 50+ question golden set, and those numbers headline the case study.

**Golden set (proposed mix of 50)**

| Type | Count | Pass condition |
| --- | --- | --- |
| Straightforward lookup | 20 | Correct answer, gold chunk in top 5 |
| Multi-hop (two docs) | 12 | Both gold chunks retrieved, answer combines them |
| No answer in corpus | 10 | System abstains, no fabricated claim |
| Ambiguous | 8 | Answer names the ambiguity or asks which case |

Each item stores: question, reference answer, gold `doc_id` + section, and type.

**Metrics** (targets are starting points; set the final bar after the Day 11 baseline)

| Metric | How it's measured | Target |
| --- | --- | --- |
| Retrieval recall@5 | Share of gold chunks in the final top 5 | ≥ 0.85 |
| MRR | Mean reciprocal rank of the first gold chunk | Report only |
| Answer correctness | LLM judge vs reference answer, 1–5 scale | Mean ≥ 4.0 |
| Faithfulness | Share of answer claims supported by retrieved context | ≥ 0.90 |
| Citation accuracy | Share of citations the judge confirms support their claim | ≥ 0.90 |
| Abstention accuracy | Correct abstain/answer decision on no-answer items | ≥ 0.80 |
| p95 latency, cost/query | Logged per run | < 8 s; report cost |

**Experiments to run (each on the full golden set)**

1. Retrieval mode: dense-only vs sparse-only vs hybrid vs hybrid + rerank.
2. Chunking: fixed-size vs header-aware vs semantic, with retrieval held at hybrid + rerank.
3. Fusion weights: 0.5/0.5, 0.7/0.3, 0.9/0.1 dense/sparse.
4. Abstention threshold: sweep it and pick the point that balances false abstentions against hallucinated answers.

**Judge check.** Hand-label 20 claim–citation pairs and compare to the LLM judge before trusting its scores; report the agreement rate in the case study.

## Build plan

Six phases over 14 days, following the guide; adjacent phases share a boundary day for handoff.

| Phase | Days | Exit criterion |
| --- | --- | --- |
| 1 · Ingestion + chunking | 1–3 | Corpus in Chroma + BM25, IDs match |
| 2 · Hybrid retrieval | 3–6 | Fused + reranked top 5 per query |
| 3 · Generation + citations | 6–9 | Verified [n] citations, abstain path |
| **4 · Evaluation** | **9–11** | **50+ Q baseline, chunking report** |
| 5 · API + dashboard | 11–13 | `docker compose up` works end to end |
| 6 · Portfolio polish | 13–14 | 4-min demo + case study with numbers |

If Phase 1 or 2 slips, cut the semantic chunker and the React frontend before touching evaluation — the eval numbers are what the case study rests on.

## Risks, open questions and portfolio framing

The biggest risk is the eval: a weak golden set or an unchecked judge makes every headline number meaningless.

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Golden set too easy or written from memory of the chunks | Inflated scores | Write questions from the docs before chunking; include the 10 no-answer and 8 ambiguous items |
| LLM judge disagrees with humans | Untrustworthy metrics | 20-pair hand-labelled agreement check (see Evaluation) |
| Semantic chunker eats the schedule | Phase 1 overruns | Ship fixed-size and header-aware first; semantic last in Phase 1 |
| Chroma and BM25 drift out of sync | Fused results reference missing chunks | Single write path keyed by `chunk_id`; startup check that both indexes hold the same IDs |
| Citation verification adds latency and cost | Slow, costly `/v1/ask` | Batch claim–citation pairs into one judge call; allow a `verify=false` flag for the dashboard comparison |
| Corpus too small to show hybrid's edge | No difference to report | Pick docs dense with identifiers (config keys, CLI flags, error codes) |

**Open questions**

- [ ] Which corpus? Candidates: the docs of an open-source project such as FastAPI or Kubernetes (Markdown, many exact identifiers), or a synthetic "internal wiki" you write. Decide by Day 1.
- [ ] OpenAI or Anthropic for generation, and which smaller model for the judge?
- [ ] Which cross-encoder, and does it run fast enough on CPU inside Docker?
- [ ] Abstention threshold: fixed number, or chosen from the Experiment 4 sweep?

**Portfolio framing.** Lead the case study with numbers, as the guide suggests: "I built a RAG system with hybrid search that achieves X% faithfulness and Y% citation accuracy on a 50-question eval suite." Back it with the hybrid vs dense-only table and the chunking comparison, and a demo under 4 minutes showing ingestion, questions of varying difficulty, citation verification catching a hallucination, and the hybrid vs dense-only toggle.
