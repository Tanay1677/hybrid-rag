"""FR-19: hybrid + rerank vs dense-only, side by side, over the F7 API. Run: `uv run streamlit run dashboard/app.py`."""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import streamlit as st

API = os.environ.get("RAG_API_URL", "http://localhost:8000")
# Right column = F6's baseline exactly (dense, no rerank), so the page shows what the eval numbers compare.
MODES = {"Hybrid + rerank": {"mode": "hybrid"}, "Dense-only": {"mode": "dense", "rerank": False}}
TILES = {"retrieval": "Retrieval", "citation_coverage": "Citation coverage", "completeness": "Completeness",
         "composite": "Composite"}


def _post(body: dict) -> tuple[int, dict, float]:
    t = time.time()
    r = httpx.post(f"{API}/v1/ask", json=body, timeout=600)  # free-tier retries can take minutes
    return r.status_code, r.json(), time.time() - t


# Streamlit reruns the script on every widget change; the cache stops that from re-asking.
# shortcut: entries never expire within a session; add a ttl if the index changes while the page is open.
@st.cache_data(show_spinner=False)
def ask_both(question: str, verify: bool, top_k: int) -> dict:
    bodies = {name: {"question": question, "verify": verify, "top_k": top_k, **m} for name, m in MODES.items()}
    with ThreadPoolExecutor(len(bodies)) as pool:  # wait for the slower call, not the sum
        return dict(zip(bodies, pool.map(_post, bodies.values())))


def show(name: str, status: int, res: dict, secs: float):
    st.subheader(name)
    if status != 200:
        st.error(f"API {status}: {res.get('detail', res)}")
        return
    ok = res["status"] == "answered"
    st.caption(f"{':green[answered]' if ok else ':orange[abstained]'} · {secs:.1f} s")
    if ok:
        st.markdown(res["answer"])
    else:
        a = res["abstention"]
        st.warning(f"**Found:** {a['found'] or '—'}\n\n**Missing:** {a['missing'] or '—'}")
        if a["suggested_docs"]:
            st.write("Suggested docs: " + ", ".join(f"`{d}`" for d in a["suggested_docs"]))

    chunks = {r["chunk_id"]: r for r in res["retrieved"]}
    for c in res["citations"]:
        r = chunks.get(c["chunk_id"])
        mark = {True: " ✓", False: " ✗", None: ""}[c["verified"]]
        label = f"[{c['ref']}] {r['doc_id']} § {r['section'] or '(top)'}{mark}" if r else f"[{c['ref']}] invalid ref"
        with st.expander(label):
            st.markdown(r["text"] if r else "The answer cites a passage number that wasn't in the context.")

    if res["confidence"]:
        for col, (k, label) in zip(st.columns(4), TILES.items()):
            col.metric(label, f"{res['confidence'][k]:.2f}",
                       help="Abstains below abstain_threshold in config.yaml" if k == "composite" else None)
    # Ranks first: long doc paths would otherwise push them out of view in a half-width column.
    st.dataframe([{"rank": i, "dense": r["dense_rank"], "sparse": r["sparse_rank"], "rerank": r["rerank_score"],
                   "doc": r["doc_id"], "section": r["section"]} for i, r in enumerate(res["retrieved"], 1)],
                 hide_index=True)


st.set_page_config(page_title="Hybrid RAG", layout="wide")
st.title("Hybrid RAG: hybrid + rerank vs dense-only")
with st.sidebar:
    verify = st.toggle("Verify citations", False, help="Runs the LLM judge: one more call per column")
    top_k = st.slider("Chunks (top_k)", 1, 20, 5)
    st.caption(f"API: {API}")

with st.form("ask"):
    question = st.text_input("Question", placeholder="How do I enable CORS?")
    asked = st.form_submit_button("Ask")

if asked:
    st.session_state.q = question.strip()
q = st.session_state.get("q")  # kept, so changing a sidebar setting re-asks instead of blanking the page
if q:
    try:
        with st.spinner("Asking both modes…"):
            results = ask_both(q, verify, top_k)
    except httpx.TransportError:
        st.error(f"Can't reach the API at {API}. Start it with `uv run uvicorn rag.api:app`.")
        st.stop()
    if any(status != 200 for status, _, _ in results.values()):
        ask_both.clear()  # don't keep an error (e.g. a missing key) cached after it's fixed
    for col, (name, r) in zip(st.columns(2), results.items()):
        with col:
            show(name, *r)
