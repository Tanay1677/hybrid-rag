# F5 plan: Generation, citations, confidence, abstention (FR-11 to FR-14)

Status: built and run on the real corpus 2026-10-22 (free models) · Spec: `docs/spec.md` · Uses: F4 `src/rag/retrieve.py` (`search`, `Hit`)

## Goal
Turn a question into the spec's `/v1/ask` response: retrieve, generate an answer with `[n]` citations from numbered context blocks, check every claim–citation pair with **one** batched judge call, compute the three confidence parts plus a composite, and either answer or return a structured abstention. All on **free** model tiers.

## History
- 2026-10-21: first built on Claude (Sonnet 5.5 generator, Haiku 5.5 judge). The account had no API credit.
- 2026-10-22: switched to free models (decision below). The pipeline logic, prompts and tests stayed. Only the model-call layer changed.

## Models (decided 2026-10-22)
| Role | Model | Provider (free tier) | Why |
|---|---|---|---|
| Generator | `gemini-3.5-flash-lite` | Google AI Studio, OpenAI-compatible endpoint | Newest stable Flash-Lite. About 500 free requests/day reported, vs about **20/day for `gemini-3.8-flash`** (unofficial, Google no longer publishes it), which can't fit one 50-question eval run. Moving to 3.8 Flash later is a one-line config change. |
| Judge | `openai/gpt-oss-120b` | Groq | Reported 30 RPM, 1,000 RPD, 8K TPM, **200K tokens/day**. Strict JSON-schema mode supported. It's from a different model family than the generator, which avoids a judge grading its own family's answers. |

The rate limits come from blogs and forums, not official tables. The first real run will show the real limits in the response headers or the 429 messages. Note: Google's free tier may use prompts for training. That's fine for the public FastAPI docs, but not for private corpora.

Spec deviation: the spec's stack table says "GPT-4o or Claude Sonnet", with the judge from the "same provider". Here they're two free providers, and per-query cost is $0 (tokens are still logged).

## Files
- `src/rag/llm.py` (new): `llm(role, system, user, schema)`, one OpenAI client per provider, plus the disk cache
- `src/rag/generate.py` (new): prompts, claim parsing, judge, confidence, abstention, `ask`
- `src/rag/config.py`: loads `.env` into the environment (no python-dotenv; `setdefault` so a real env var wins; surrounding quotes stripped)
- `config.yaml`: `models.generator` / `models.judge` hold `{model, base_url, key_env, effort}`. `generation` adds confidence weights, `context_min_score`, `cache_dir` and `suggested_docs`.
- `.env.example`: `GEMINI_API_KEY=`, `GROQ_API_KEY=`. `.gitignore`: `.cache/`
- `pyproject.toml`: `anthropic` removed, `openai` added (both providers use its API format)
- `tests/test_generate.py`, `tests/test_llm.py` (new)

## Design
```python
llm(role, system, user, schema, client=None) -> (dict | None, usage)   # role = "generator" | "judge"
build_context(hits) -> str                    # "[1] doc_id › heading\n<text>" blocks
claims(answer) -> list[tuple[str, list[int]]] # sentence, refs it cites
judge(pairs, hits, call) -> (dict[int, bool], usage)   # one call for all pairs
ask(idx, question, mode="hybrid", weights=None, top_k=None, verify=True, rerank=..., call=llm) -> dict
```
`ask` returns exactly the spec's response JSON (`answer, status, citations, confidence, retrieved, abstention`) plus `usage` (per call: model, input/output tokens, `cached`). F7 only wraps it.

| Decision | Choice | Why |
|---|---|---|
| LLM seam | One function `llm(role, ...)`. Model, endpoint, key and effort come from config by role. Tests pass a fake `call`. | No network in tests. Changing the provider or model only touches config. |
| Output format | `response_format: json_schema` with `strict: true` for both roles | Valid JSON that matches the schema, with no brittle parsing |
| Bad output | `finish_reason != "stop"` (length, content filter) or unparseable JSON → `None`. The generator then abstains, and the judge marks all pairs unverified. | Never read half an answer |
| Generator output | `{answer, completeness (0–1), found, missing}` | Completeness and the abstention text come from the same call, so `verify=false` still gets them. shortcut: completeness is self-reported; switch to a judge score if F6 shows it's miscalibrated |
| Judge | One call per answer: `{verdicts: [{id, supported}]}`. The passages are listed once. **Each claim is judged against all its cited passages together** (changed after the real run, see Results). | Spec risk mitigation: batch all pairs. shortcut: in a jointly supported multi-cite sentence every ref passes; judge per ref if F6's hand labels disagree |
| Claims | Split the answer into sentences after removing fenced code blocks. Each sentence's `[n]`, `[n][m]` or `[n, m]` markers are its citations. A citation left after the period belongs to the sentence before. | shortcut: regex sentence split, code blocks aren't claims; good enough for prose answers |
| Citation `verified` | Per ref: true only if every claim citing it is supported. A ref outside the context → `chunk_id: null, verified: false`. With `verify=false`: `verified: null`. | FR-12 "flag unsupported citations" |
| Retrieval confidence | Top `rerank_score`; without rerank, top RRF score ÷ the best possible (`sum(weights)/(k+1)`) | Both land in [0, 1] |
| Citation coverage | Share of claims with ≥ 1 supported citation (with `verify=false`: ≥ 1 valid citation) | Uncited claims count against it |
| Composite | Weighted mean: retrieval 0.4, coverage 0.4, completeness 0.2 (config). Abstain if below `abstain_threshold` (0.5 until the Experiment 4 sweep). | FR-13 |
| Abstention | `{found, missing, suggested_docs}`: `found`/`missing` from the generator. `suggested_docs` = distinct `doc_id`s of the **relevant** hits (those that passed `context_min_score`), best first, max 3; empty when nothing relevant was found. | FR-14 |

## Free-quota optimizations
| # | What | Where | Saves |
|---|---|---|---|
| 1 | **Disk cache** of every successful LLM response, at `.cache/llm/<sha256>.json`. The key covers model, endpoint, effort, max_tokens, system, user and schema. Failures aren't cached, so a later run retries them. | `llm.py` | Reruns, the threshold sweep and repeated demo questions cost 0. A run stopped by a daily limit resumes where it stopped. |
| 2 | **Low effort** on both models (`reasoning_effort: low`). gpt-oss reasoning tokens count against Groq's tokens/day. | config | Fewer output tokens and lower latency |
| 3 | **Drop chunks with rerank score < `context_min_score` (0.02)** before generating | `ask` | Context tokens, and bad citations to irrelevant chunks |
| 4 | **Skip the LLM entirely** when no chunk passes that score, or there are no hits. Abstain with the suggested docs. | `ask` | Most no-answer questions cost 0 calls |
| 5 | **One judge call per answer**, with only the cited passages, each sent once | `judge` | ~1 judge call instead of one per claim |
| 6 | **Retries** honour `retry-after` (OpenAI SDK, `max_retries=5`). shortcut: no client-side pacing; add it if F6 runs keep hitting the 8K tokens/min limit. | `llm.py` | Rate-limit bumps don't fail a run |

For F6 (designed there, not built here): generate answers only for Experiment 1's three setups. Chunking and weights use retrieval metrics only, and the threshold sweep re-scores saved answers. Merge the citation check and the correctness grade into one judge call per question. Tune prompts on a 5-question subset. Expected load: about 150 generator calls and about 150 judge calls for all of F6, which is a day or two of free quota.

Risk: if `context_min_score` is too high, answerable questions get skipped. Experiment 4 sweeps it together with `abstain_threshold`.

## Not building
- Streaming answers (the API returns one JSON object).
- Client-side rate pacing (see #6).
- Cost in dollars: it's $0 on free tiers. F6 reports tokens.

## Tests
`tests/test_generate.py` (fake `call`, fake hits):
1. `claims` parses `[1]`, `[1][2]`, `[1, 3]`, ignores code blocks, keeps uncited sentences, and attaches a citation that comes after the period.
2. A full `ask` with one supported and one unsupported citation gives `verified` true/false per ref, coverage 0.5, and exactly one judge call with both claims.
3. A ref outside the context is flagged with `chunk_id: None, verified: False`.
4. An empty index abstains without calling the LLM, and a low composite abstains with `suggested_docs` filled.
5. `verify=False` never calls the judge and returns `verified: None`.
6. A generator failure (`None`) abstains.
7. A low-score chunk is left out of the prompt, and when every chunk is low-score the LLM is never called (and no docs are suggested).
10. A sentence citing `[1][2]` is sent to the judge once, with both passages, and both refs verify.

`tests/test_llm.py` (fake OpenAI client, tmp cache dir):
8. The second identical call is served from the cache (`cached: True`, no API call), and a different prompt calls again.
9. Truncated output (`finish_reason: length`) or invalid JSON returns `None` and isn't cached.

## Done when
`uv run pytest` passes (**37 passed** on 2026-10-22), and on the real index the three questions in the run script (session per request, CORS `max_age`, Kafka consumer groups → should abstain) give cited answers and an abstention. Latency, tokens and the real rate limits get recorded below.

## Results (2026-10-22, real `.index`, header strategy, rerank on, M5 CPU)
| Question | Status | Citations | Composite | Latency (warm, uncached) | Tokens gen / judge |
|---|---|---|---|---|---|
| Keep a DB session open for one request | answered | sql-databases#0014 ✓ | 0.97 | (first query in a process: +~15 s model load) | 1,425 / 563 |
| Default `max_age` for CORS | answered: "600 seconds" | cors#0007 ✓ | 0.98 | 2.1 s | 1,190 / 445 |
| Custom status code from a path operation | answered | [5] ✓ [1] ✓ | 1.00 | 4.1 s | 1,273 / 775 |
| Add a background task | answered | [4] ✓ | 1.00 | 2.4 s | 1,734 / ~500 |
| Configure Kafka consumer groups | **abstained, 0 LLM calls** | – | – | 0.2 s | 0 / 0 |

- **Latency:** 2–4 s warm, inside the spec's 8 s p95 target. The first query in a fresh process pays about 15 s to load bge and the cross-encoder. F7 should load both at startup.
- **Tokens:** about 1.1–1.7K per answer call and about 0.4–0.9K per judge call, so about 2–2.5K per verified question. Groq's 200K/day judge budget fits about 250 judge calls/day, more than the earlier estimate of ~100.
- **Cache:** rerunning the same questions made 0 API calls (`cached: True`); a cached question returns in about 0.1 s.
- **Fix 1, judge:** a correct sentence citing `[5]` for one half and `[1]` for the other was sent as two pairs, each with the whole sentence, so both failed ("partial support"), giving composite 0.60. Now it's one claim with both passages, and both verify (composite 1.00).
- **Fix 2, suggested docs:** the Kafka abstention suggested `cors.md` and similar pages, which were the very chunks just dropped as irrelevant. Suggestions now come only from relevant chunks.
- Gemini's OpenAI-compatible endpoint accepted `json_schema` with `strict: true` and `reasoning_effort: low` for Flash-Lite. Groq accepted both for gpt-oss-120b.
- Not checked yet: the real daily limits (no 429s seen across 6 calls each). F6's first full run will show them.
