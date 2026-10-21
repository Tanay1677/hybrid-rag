# F4 plan: Retrieval (FR-7 to FR-10)

Status: built 2026-10-21 · Spec: `docs/spec.md` · Uses: F3 `src/rag/index.py` (`Index`, `embed`, `tokenize`)

## Goal
Given a question, return the top 5 chunks: dense (bge cosine) and sparse (BM25) search, each top 10, fused with weighted RRF, then reranked by a cross-encoder. Each hit carries its per-stage ranks and scores, so `/v1/ask` (F7) and the dashboard (F8) can show them.

## Files
- `src/rag/retrieve.py` (new)
- `config.yaml`: add `models.query_prefix`
- `tests/test_retrieve.py` (new)

## Design
```python
@dataclass
class Hit:
    chunk_id: str; text: str; metadata: dict
    dense_rank: int | None; sparse_rank: int | None    # 1-based; None = not in that list
    rrf_score: float; rerank_score: float | None       # rerank in [0, 1] (sigmoid of the logit)

dense(idx, q, k) -> list[str]                          # chunk_ids, best first
sparse(idx, q, k) -> list[str]                         # BM25 hits with score > 0 only
rrf(lists: dict[str, list[str]], weights: dict, k=60) -> list[tuple[str, float]]
cross_encoder(q, texts) -> list[float]                 # default reranker; model cached
search(idx, q, mode="hybrid", weights=None, rerank=cross_encoder) -> list[Hit]
```

| Decision | Choice | Why |
|---|---|---|
| Modes | `hybrid` = dense + sparse; `dense` / `sparse` = one list. Every mode goes through `rrf`, so ranks and scores are computed the same way. | Matches the spec's API `mode: hybrid \| dense \| sparse`, with one code path |
| k | dense 10 and sparse 10 (spec FR-7/8, from config); fused candidates capped at `rerank_candidates` = 20; keep `rerank_keep` = 5 | Spec values. Discrepancy #10: the fused list is ≤ 20 when the two lists overlap. Kept as specified. |
| RRF | `sum(w_i / (k + rank_i))`, k = 60. Weights come per request, defaulting to config 0.7 / 0.3. | Spec formula exactly, FR-9 |
| Query embedding | `query_prefix + q` for bge ("Represent this sentence for searching relevant passages: "), with chunks embedded without a prefix | bge-v1.5's recommended asymmetric setup. The prefix lives in config, so changing the model means changing config. |
| BM25 zero scores | Dropped | bm25s returns k results even when no term matched (seen in F3) |
| Rerank | `rerank` is a function argument. The default is the MS MARCO MiniLM cross-encoder, with sigmoid applied to its logits (it outputs raw logits, about -11 to +8). `rerank=None` turns reranking off, which Experiment 1 needs (hybrid vs hybrid + rerank). | Tests pass a fake, and eval can switch it off |
| Rerank input | The plain chunk text | It's what the generator will see |
| Empty index or no hits | Return `[]` | F5 turns that into an abstention |

## Not building
- Query rewriting / HyDE (S-2).
- Retrieval-confidence math: FR-13 belongs to F5. F4 only hands it `rerank_score` and the ranks.
- MMR / diversity.

## Tests (`tests/test_retrieve.py`, fake embedder + fake reranker)
1. `rrf` matches the spec formula on hand-ranked lists, weights change the order, and a chunk found by both lists beats one found by a single list.
2. An exact identifier (`max_retries`) that the fake dense search misses is found by `sparse` and comes out first in `hybrid` + rerank, but isn't in the `dense` top 5. Without rerank it reaches the top 5 only at 0.5/0.5 weights, not 0.7/0.3 (see Findings).
3. Hits carry correct `dense_rank` / `sparse_rank` (`None` when absent). `sparse` mode never sets `dense_rank`.
4. With a reranker, the result order follows the rerank scores and at most `keep` = 5 hits are returned. With `rerank=None`, the order follows RRF and `rerank_score` is `None`.
5. An empty index returns `[]`, and BM25 hits that scored zero are dropped.

## Done when
`uv run pytest` passes, and on the real `.index` (header strategy) a few exact-token queries and paraphrase queries are compared across dense, hybrid and hybrid + rerank, with rerank latency on CPU measured.

## Results (real `.index`, header strategy, 1,517 chunks, CPU)
| Question | dense top 1 | hybrid top 1 | hybrid + rerank top 1 |
|---|---|---|---|
| default `max_age` for CORS | cors#0007 ✓ | cors#0007 ✓ | cors#0007 ✓ |
| what `response_model_exclude_unset` does | response-model#0031 | same | same |
| `root_path` behind a proxy | behind-a-proxy#0016 | same | behind-a-proxy#0006 |
| run code on startup/shutdown | events#0010 | events#0000 | events#0010 |
| DB session open for one request | advanced-dependencies#0013 | same | **dependencies-with-yield#0001** |
| send a file without loading it into memory | request-files#0003 | **stream-data#0001** | **stream-data#0001** |

These were checked by eye, not scored; the scored numbers come from F6. Latency: dense ≈ 15 ms, hybrid ≈ 15 ms, and **+ rerank ≈ 110–145 ms** for 20 candidates, which answers the spec's open question "does the cross-encoder run fast enough on CPU?" with a yes.

## Findings for F6 (evaluation)
1. **At 0.7/0.3, BM25-only hits can't beat dense hits without reranking.** A sparse-only rank-1 hit scores 0.3/61 ≈ 0.0049, and every dense top-10 hit scores ≥ 0.7/70 = 0.010. So "hybrid" without rerank is just dense order, with chunks found by both lists boosted. Only the reranker, which sees all ~20 fused candidates, can bring up a BM25-only hit. Experiment 3 (weights 0.5/0.5, 0.7/0.3, 0.9/0.1) will show this, and a test (`test_sparse_only_hit_needs_rerank_or_even_weights`) pins the behaviour.
2. **Natural-language questions hide the exact-token advantage.** Questions with words around the identifier are easy for dense search too. To show hybrid's edge, the golden set's 20 lookup questions should include identifier-heavy, low-context ones (e.g. "`openapi_extra`", "`--forwarded-allow-ips` default").
