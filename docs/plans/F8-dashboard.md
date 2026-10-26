# F8 plan: Dashboard (FR-19)

Status: built 2026-10-26 · Spec: `docs/spec.md` FR-19, "Reviewer: toggle hybrid vs dense-only" · Uses: F7 `/v1/ask`

## Context
The spec's reviewer persona should be able to judge the build in minutes. They ask a question and see, side by side, what hybrid + rerank and dense-only return. FR-19 asks for clickable citations, the ranked chunks and the confidence breakdown, with both modes next to each other. The dashboard is only an HTTP client of the F7 API, so it never loads models or the index itself.

## Files
- `dashboard/app.py` (new, about 80 lines): one Streamlit page.
- `src/rag/api.py`: add each retrieved chunk's `text` to the `/v1/ask` response, so citations can expand to the passage (see below).
- `tests/test_dashboard.py` (new).
- No new dependencies: `streamlit` and `httpx` are already in `pyproject.toml`.

## The page
- **Input:** a question box and an **Ask** button.
- **Sidebar:**
  - `verify`, default **off**. The spec's risk table calls for the dashboard to skip the judge so it's fast. Turning it on shows verified/unverified citations, at the cost of one more LLM call per column.
  - `top_k`, default 5.
  - The API URL, read from `RAG_API_URL` (default `http://localhost:8000`, which F9 sets to the compose service name).
- **Two columns, requested in parallel** (a 2-thread pool, so the wait is the slower call, not the sum):
  - **Left: Hybrid + rerank** sends `{mode: "hybrid"}`.
  - **Right: Dense-only** sends `{mode: "dense", rerank: false}`. This is exactly F6's baseline, so the dashboard shows the comparison the eval numbers measured.
- **Each column shows:**
  1. The status, as a green "answered" or amber "abstained" badge, plus the latency.
  2. The answer text with its `[n]` markers. On an abstention it shows `found`, `missing` and `suggested_docs` instead.
  3. **Citations:** one expander per `[n]`, labelled `[n] doc_id § section` plus a ✓/✗ when verify is on. Opening it shows the chunk text. Streamlit can't make inline `[n]` text clickable, so the expanders are the clickable citations.
  4. **Confidence:** four `st.metric` tiles (retrieval, citation coverage, completeness, composite), with the abstain threshold in the composite's help text.
  5. **Ranked chunks:** a table of the top-k with rank, doc_id, section, dense_rank, sparse_rank and rerank_score. It shows *why* hybrid found something dense didn't (a sparse_rank where dense_rank is empty).
- **Errors:** an API error shows its `detail` in that column (a 503 names the missing key or the provider error). The other column still renders. If the API isn't reachable at all, the page says so and gives the command to start it.
- **Caching:** `st.cache_data` on the request body, so moving a sidebar widget or reopening an expander doesn't re-ask. Streamlit reruns the whole script on every widget change. `shortcut: cache never expires within a session; fine for a demo, add a ttl if the index changes while it runs.`

## API change: chunk text in `retrieved`
`retrieved` currently carries ids and ranks but not text, so citations can't expand. `/v1/ask` will fetch the top-k texts with one `idx.col.get(ids=...)` call and add `text` to each `Retrieved`. `generate.ask` stays unchanged, so the committed F6 results don't change shape. The extra payload is about 5 KB per answer. `tests/test_api.py` gets one assert that `retrieved[0].text` is the chunk.

## Not building
- Login.
- Document upload in the UI (`/docs` already covers `/v1/ingest`).
- Weight sliders (Exp 3 showed weights don't matter with rerank).
- Answer streaming (stretch S-3).
- Chat history.
- Highlighting the cited sentence inside the chunk.

## Tests (`tests/test_dashboard.py`)
Streamlit's own `AppTest` runs the script headless, with `httpx.post` monkeypatched to return canned `/v1/ask` responses:
1. After asking, both columns render: an answer on the left, an abstention with suggested docs on the right, and four metric tiles in each answered column.
2. A 503 from one mode shows its `detail`, and the other column still renders.

## Done when
- `uv run pytest` is green.
- With the API running, `uv run streamlit run dashboard/app.py` answers "How do I enable CORS?" in both columns.
- A citation expander shows the CORS chunk text.
- An identifier question such as "what does `openapi_extra` do" shows a visible difference between the two columns.

## Deviations found while building
1. **The cache covers both calls together** (`ask_both`), not each call. Calling a `st.cache_data` function from worker threads lacks Streamlit's script context, so the thread pool runs inside the cached function instead.
2. **An error clears the cache** (`ask_both.clear()`). Otherwise a 503 for a missing key would stay cached after you fix `.env`.
3. **The last question is kept in `st.session_state`.** Changing a sidebar setting then re-asks with the new settings instead of blanking the page.

## Result
- **49 tests pass** (2 new in `tests/test_dashboard.py`, plus 1 new assert in `tests/test_api.py`).
- Live run against the real API, driven headlessly with `AppTest`:
  - **"How do I enable CORS?"** Hybrid + rerank answered in 4.1 s with composite 0.99. Dense-only also answered, but with composite 0.65 and citation coverage 0.22 (most sentences uncited). That's the visible difference.
  - **"what does openapi_extra do".** Both modes found the "OpenAPI Extra" section, with composite 1.0 each. This phrasing is easier than golden item L02.
- `streamlit run` boots, and `/_stcore/health` returns ok.
- Not checked: the page in a real browser.
