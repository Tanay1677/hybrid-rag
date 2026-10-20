# F3 plan: Index, one write path (FR-4, FR-5, FR-6)

Status: built 2026-10-20 · Spec: `docs/spec.md` · Earlier features: F1 `src/rag/ingest.py`, F2 `src/rag/chunking.py`

## Goal
Write each chunk once, by `chunk_id`, to both a ChromaDB collection (dense) and a BM25 index (sparse). Skip near-duplicates, and make sure the two stores can never disagree on which IDs they hold.

## Files
- `src/rag/index.py` (new): the `Index` class, `tokenize`, and `embed`.
- `src/rag/config.py` (new, one line): `CONFIG = yaml.safe_load(config.yaml)`.
- `config.yaml`: add `index.dir: .index`.
- `.gitignore`: replace the `chroma/` line with `.index/`.
- `pyproject.toml`: declare `numpy`. It's already installed through sentence-transformers and is now used directly.
- `tests/test_index.py` (new).

## Design
```python
embed(texts) -> list[list[float]]        # bge-small, normalized; also the embed= for F2's semantic chunker
tokenize(text) -> list[str]              # shared by indexing and F4 queries

class Index:
    def __init__(self, strategy, root=Path(".index"), embed=embed)
    def add(self, chunks) -> dict        # {"added": n, "duplicates": [chunk_id, ...]}
    def delete(self, doc_id) -> int
    def ids(self) -> set[str]            # ids in Chroma
    def check_sync(self)                 # raises RuntimeError if Chroma ids != BM25 ids
    bm25, bm25_ids                       # for F4
```

| Decision | Choice | Why |
|---|---|---|
| Chroma client | `PersistentClient(root/"chroma")`. shortcut: switch to `HttpClient` for the compose stack in F9 | No server needed for dev or tests |
| Collections | One per strategy, `chunks_<strategy>`, with `configuration={"hnsw": {"space": "cosine"}}` | Discrepancies #1 and #12: Chroma defaults to l2, and the strategies have parallel ID sets |
| Embeddings | Computed by us and passed in; Chroma's own embedding function isn't used | One model for docs and queries; tests inject a fake |
| Text that gets embedded and BM25'd | **Vectors: `text` only.** BM25: `heading + "\n" + text`. Chroma stores `text`. | *Changed during the build:* with the heading embedded, identical text under different headings scored as low as 0.875, so dedup missed it. Headings still help BM25. |
| Metadata | `doc_id, chunk_index, section_heading, strategy, char_count, content_hash`, plus `page` only when it isn't None | Discrepancy #2: Chroma can't store None |
| Re-ingesting a doc | `add` deletes that doc's existing chunks first | The chunk IDs are the same, so without this every chunk would dedup against its old self |
| Dedup (FR-6) | Skip a chunk when cosine similarity > **0.98** (spec: 0.95; see Results) against existing chunks **or** chunks earlier in the same batch, and log each one | The FastAPI docs reuse the same code example on several pages |
| BM25 | `bm25s`, rebuilt from Chroma's IDs and documents after every add or delete, saved to `root/bm25/<strategy>/` with `ids.json` | Discrepancy #3: bm25s can't update an index incrementally. Rebuilding from Chroma makes Chroma the single source of truth. |
| Tokenizer | Lowercase. Keep whole identifiers (`max_retries`, `app.get`, `x-api-key`) **and** their parts (`max`, `retries`). Drop bm25s's English stopwords. | Discrepancy #4: exact tokens are the whole reason for doing hybrid |
| Sync check | `check_sync()` compares the Chroma and BM25 ID sets. It runs after every write, and F7 will run it at startup. | Spec risk: "Chroma and BM25 drift out of sync" |
| Embedding model | Loaded once on first use (`functools.cache`) | It takes about 1 s and ~130 MB, so tests never load it |

## Not building
- The `/v1/documents` listing (F7 builds it from metadata).
- Qdrant (S-4).
- Content-hash skip on re-ingest (S-1).
- The query prefix for bge: it applies to queries only, so it belongs in F4.

## Tests (`tests/test_index.py`, fake embedder, tmp dir)
1. `tokenize("Set max_retries via app.get")` contains `max_retries`, `max`, `retries`, `app.get`, `app` and `get`, and no stopwords.
2. After `add`, Chroma and BM25 hold the same IDs, and a BM25 search for `max_retries` returns that chunk first.
3. A chunk nearly identical to an existing one, or to one earlier in the same batch, is skipped and reported.
4. Adding the same doc again replaces it (no duplicates reported, same ID count), and `delete` removes it from both stores.
5. A chunk with `page=None` is stored without a `page` key, and the collection uses cosine space.
6. A new `Index` on the same folder loads the saved BM25 and passes `check_sync`.

## Done when
`uv run pytest` passes, and indexing the real FastAPI corpus with the `header` strategy and bge-small passes `check_sync`, reporting the duplicate count and the time taken.

## Results (real corpus, `header` strategy, bge-small, CPU)
- 1,658 chunks: **1,517 indexed, 141 near-duplicates skipped**, 30 s end to end, `check_sync` passes, and reloading from disk takes 0.01 s.
- BM25 exact lookups land on the right chunks: `max_age` → `tutorial/cors.md::header::0007`, and `response_model_exclude_unset` → `tutorial/response-model.md::header::0025`.

## Deviations from the spec found while building
1. **Dedup threshold 0.95 → 0.98.** bge-small packs similarities high. At 0.95, about half of the "duplicates" were neighbouring chunks of the same section, so real content was being dropped. Measured on text-only vectors: all 172 exact-duplicate pairs score 1.000. Non-exact pairs above 0.98 are true near-duplicates (one punctuation change, repeated code). Between 0.97 and 0.98 are different versions of an example, which are worth keeping.
2. **Corpus fix.** `advanced/stream-data.md` inlined five copies of a 4 KB base64 PNG, which became junk chunks. `scripts/vendor_fastapi.py` now replaces them with `<base64 data omitted>`.
