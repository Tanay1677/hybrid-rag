# F6 plan: Evaluation (FR-15 to FR-17)

Status: built and run 2026-10-22; judge check done 2026-10-24 (20/20 agree) · Spec: `docs/spec.md` § Evaluation · Uses: F4 `search`, F5 `ask` / `llm` (free tiers, disk cache)

## Goal
Produce numbers the case study can lead with. That means a 50-question golden set, the spec's metrics, and the four experiments, all on free-tier quota. The headline claim to test is that **hybrid + rerank beats dense-only on recall@5 and faithfulness.**

## Files
- `eval/golden.jsonl` (new): 50 items
- `src/rag/evaluate.py` (new): golden-set loader and validator, metrics, experiments, threshold sweep, judge-agreement check. CLI: `python -m rag.evaluate exp1|exp2|exp3|exp4|judge-check [--ids L01,L02]`
- `scripts/seed.py` (new): builds the index for one strategy from `data/sample/fastapi`. Experiment 2 needs fixed and semantic indexes, and F9's seed step reuses it.
- `eval/reports/*.md` (one per experiment) and `eval/results/*.json` (raw per-item output, so Exp 4 and later reports can re-score without new calls). Both are committed.
- `eval/judge_check.jsonl`: 20 pairs for you to hand-label. The judge's verdicts are kept separately, so the labelling is blind.
- `src/rag/generate.py`: one fix (below)
- `tests/test_eval.py` (new)

## Golden set (FR-15)
```json
{"id": "L01", "type": "lookup", "question": "...", "reference": "...",
 "gold": [{"doc_id": "tutorial/cors.md", "section": "Use CORSMiddleware"}]}
```
| Type | Count | Gold | Pass condition (spec) |
|---|---|---|---|
| `lookup` (L01–L20) | 20 | 1 section | correct answer, gold in top 5 |
| `multihop` (M01–M12) | 12 | 2 sections, 2 different docs | both gold retrieved, answer combines them |
| `noanswer` (N01–N10) | 10 | none | abstains |
| `ambiguous` (A01–A08) | 8 | 1–2 sections | answer names the ambiguity |

- **Gold is a (doc_id, section heading) pair, not a chunk_id.** Chunk IDs differ per strategy, but sections don't, so one golden set serves all three chunkers. A retrieved chunk is gold if its `doc_id` and `section_heading` match.
- **Validation:** the loader checks every gold pair against `ingest.load()` of the source file and fails loudly on a typo. Without this, a misspelled heading silently scores 0.
- **Writing it:** I draft questions from the source `.md` files (not from chunks), phrased the way a user would ask, not copied from the docs. Following the F4 finding, about 8 of the 20 lookups are identifier-heavy with little context (e.g. "`openapi_extra`?", "default `--forwarded-allow-ips`"). The no-answer items sit close to the docs' topics (Kafka, GraphQL subscriptions, Django ORM), not far off-topic.
- **Risk: the person who built the system writes its test.** You review the file before the numbers count. I flag that step in the report.

## Metrics (FR-16)
| Metric | Computed as | Needs LLM? |
|---|---|---|
| recall@5 | Per item: share of its gold sections in the final top 5. Averaged over lookup, multihop and ambiguous. | no |
| MRR | 1 / rank of the first gold section (0 if absent) | no |
| Correctness 1–5 | Judge (gpt-oss) compares the answer with the reference; ambiguous items score high only if the answer names the ambiguity. **An abstention on an answerable item scores 1.** | 1 call/item |
| Faithfulness | Mean `citation_coverage` from `ask` (share of claims with a supported citation) over answered items | no extra (from `ask`) |
| Citation accuracy | Verified citations ÷ all citations, over answered items | no extra |
| Abstention accuracy | Share of no-answer items abstained; **false-abstention rate** on answerable items reported next to it | no |
| p95 latency | Over items whose LLM calls were **not** cached, since cached runs would fake it | no |
| Cost | Token totals per model; $0 on free tiers | no |

Correctness and citations stay **two separate judge calls**, not merged as I suggested earlier. Merging would mean the eval checks citations with its own prompt instead of the production judge it's meant to measure. The extra call is small (about 600 tokens).

## Experiments
| # | Runs | Generation? | Why that much |
|---|---|---|---|
| 1 · Retrieval mode | dense, sparse, hybrid, hybrid + rerank. "dense-only" means **no rerank**: it's the baseline the spec's headline compares against. | **dense** and **hybrid + rerank** only (2 × 50) | The headline needs faithfulness on exactly these two. The other two get retrieval metrics. |
| 2 · Chunking | fixed / header / semantic, at hybrid + rerank | none (the header winner's generation is already in Exp 1) | Retrieval metrics are what chunking changes. Spec deviation: no per-chunker faithfulness. |
| 3 · Fusion weights | 0.5/0.5, 0.7/0.3, 0.9/0.1, each **with and without rerank** | none | F4 found that weights only matter without rerank (at 0.7/0.3 BM25-only hits can't reach the top 5). Both views are free. |
| 4 · Thresholds | Re-scores the Exp 1 hybrid + rerank results for `abstain_threshold` 0–1 (step 0.05), and the top rerank score for `context_min_score` | none | Picks the point balancing false abstentions against answered no-answer items. Writes both values to `config.yaml`. |

**Quota:** about 100 generator calls (Gemini) and about 190 judge calls (gpt-oss, citations plus correctness, ~110K tokens). That fits one day of free quota, and the cache makes every rerun free. Prompt tuning uses `--ids` on 5 items first.

## Judge check (spec)
`judge-check` takes 20 claim–citation pairs from the Exp 1 results (mixed: about half supported, half not, per the judge), writes the claim and passage to `eval/judge_check.jsonl` with `"human": null` for you to fill, and keeps the judge's verdicts in a separate file. Run it again after labelling to get the agreement rate in the report. **This needs about 15 minutes of your time; I can't label for you.**

## Fix found while planning
`retrieval_confidence` without rerank divides by `sum(all weights)`. In dense-only mode the best possible score is 0.7/61, not 1/61, so confidence tops out at 0.7. It will divide by the weights of the lists actually searched.

## Not building
- RAGAS or other eval frameworks (each metric is a few lines; RAGAS adds its own unchecked LLM calls).
- Per-chunker generation (see Exp 2).
- A golden set bigger than 50.

## Tests (`tests/test_eval.py`, no LLM)
1. recall@5 and MRR on hand-made results: multihop with 1 of 2 gold gives 0.5, and gold at rank 3 gives MRR 1/3.
2. Golden validation rejects a gold section that doesn't exist in the doc.
3. The threshold sweep counts abstentions and false abstentions correctly on a few fake items.
4. Latency p95 ignores cached items.
5. Dense-only retrieval confidence reaches 1.0 for a rank-1 hit (the fix above).

## Done when
`uv run pytest` passes (**42 passed**), `eval/golden.jsonl` validates, Exp 1–4 reports exist in `eval/reports/`, `config.yaml` carries the swept threshold, and the judge-check file is ready for your labels.

## Deviations found while building
1. **Latency includes free-tier rate-limit waits.** The OpenAI SDK retries 429s inside the call, so a few items waited minutes; one waited about 5.8 h, probably backoff plus the laptop sleeping. p95 is meaningless here, so the reports show the **median** too. The spec's p95 < 8 s can't be measured honestly on free tiers without client-side pacing.
2. **Exp 4 picks the middle of the best plateau**, not its lowest edge. The lowest tied value sits right next to a drop.
3. **Judge check uses 6 swapped negatives.** All of the system's own citations verified, so a sample of real pairs would be all "yes" and couldn't test whether the judge says "no". 6 of the 20 pairs pair a real claim with a passage cited for a different question. The production `judge()` runs once on exactly these 20 pairs.
4. `context_min_score` isn't written by Exp 4. It's reported only, and 0.02 stays: 0.05 already starts skipping answerable items.
5. `ask` now also returns `doc_id`/`section` per retrieved chunk and per-claim verdicts (`claims`). The eval needs them, and so will the dashboard. Without rerank, retrieval confidence now normalizes by the lists actually searched (dense-only used to top out at 0.7).

## Results (2026-10-22, header chunks, free models, 50 items)
**Headline (Exp 1, dense-only vs hybrid + rerank):**

| Metric | dense | hybrid + rerank | Spec target |
|---|---|---|---|
| recall@5 | 0.762 | 0.762 | ≥ 0.85 ✗ |
| MRR | 0.670 | **0.745** | report |
| correctness (1–5) | 4.23 | **4.45** | ≥ 4.0 ✓ |
| faithfulness | 0.961 | **0.991** | ≥ 0.90 ✓ |
| citation accuracy | 0.986 | **1.000** | ≥ 0.90 ✓ |
| abstention accuracy | 1.0 | 1.0 | ≥ 0.80 ✓ |
| false abstention | 0.05 | 0.05 | report |
| median latency | 3.5 s | 7.2 s | p95 < 8 s (not measurable, see deviation 1) |

- **Hybrid + rerank beats dense-only on MRR, correctness, faithfulness and citation accuracy, but ties on recall@5.** The spec's headline claim holds for faithfulness and not for recall.
- **Recall misses the 0.85 target because of multi-hop (0.625) and ambiguous (0.5) items.** Lookups are at 0.95. Those items have two gold sections, and the second one often doesn't make the top 5.
- **Rerank's value is ordering, not finding.** MRR goes from 0.667 to 0.745, while recall is flat (hybrid 0.762 with or without rerank).
- **Exp 2 (chunking):** header 0.762 / fixed 0.725 / semantic 0.762 recall; semantic has the best MRR (0.758 vs 0.745) and the best lookup recall (1.0). Header stays the default: equal recall, and semantic costs about 2× the chunks.
- **Exp 3 (weights):** with rerank, all weights give identical results (rerank reorders the same ~20 candidates). Without rerank, 0.5/0.5 hurts ambiguous recall (0.31 vs 0.56). 0.7/0.3 stays.
- **Exp 4:** `abstain_threshold` 0.4–0.55 tie (balanced accuracy 0.975), so 0.5 stays. Below 0.35, no-answer items start getting answered.
- **Quota:** the whole of Exp 1 used about 93K Gemini and 46K Groq tokens (uncached), well within one day's free tier. Exp 2–4 used none.
- **Judge check (2026-10-24):** your blind labels agree with the production judge on **20/20 pairs (100%)**, 6 of them swapped negatives. That's a small sample: it shows the judge rejects passages about the wrong topic, not that it catches subtle partial support.
- **Misses worth a look (not tuned, to avoid fitting the test set):** L02 `openapi_extra` (missed in every mode), M01 (both gold sections missed), and false abstentions on L16 and A03.

## Waiting on you
1. ~~**Review `eval/golden.jsonl`.**~~ Skipped by choice (2026-10-24). The golden set is **not human-reviewed**, so state that next to the numbers in the README. Mechanical check done: grep confirms none of the 10 no-answer topics is covered in the docs (Redis appears 3× but never for response caching). I wrote it, and I also built the system it tests. Fix any question or reference that's wrong or too easy.
2. ~~**Label `eval/judge_check.jsonl`.**~~ Done: 20/20 agree. Set `"human"` to `true` or `false` for each of the 20 pairs: does the passage fully support the claim? Don't peek at `eval/judge_check_llm.json`. Then run `uv run python -m rag.evaluate judge-check` to get the agreement rate.
