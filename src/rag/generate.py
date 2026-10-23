"""FR-11 to FR-14: grounded answer with [n] citations, batched citation judge, confidence, abstention."""
import re

from rag.config import CONFIG
from rag.index import Index
from rag.llm import llm
from rag.retrieve import Hit, cross_encoder, search

G = CONFIG["generation"]

SYSTEM = """You answer questions using only the numbered context blocks provided.
- Cite every factual sentence with the block number(s) it comes from, e.g. "Use Depends [2]." or "... [1][3]." Put the citation before the sentence's final period.
- Never use outside knowledge. If the context does not fully answer the question, say plainly "The documentation provided does not contain enough information about ..." for the part that is missing.
- completeness: your estimate from 0 to 1 of how much of the question the context answers.
- found: one sentence on what the context does cover. missing: one sentence on what it doesn't (empty if nothing)."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "completeness": {"type": "number"},
                   "found": {"type": "string"}, "missing": {"type": "string"}},
    "required": ["answer", "completeness", "found", "missing"],
    "additionalProperties": False,
}

JUDGE_SYSTEM = """You check citations. For each claim, decide whether its cited passages, taken together, fully support it.
supported = true only if the passage states or directly implies the claim. Partial or related-but-different support is false."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"verdicts": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "supported": {"type": "boolean"}},
        "required": ["id", "supported"], "additionalProperties": False}}},
    "required": ["verdicts"],
    "additionalProperties": False,
}

REF = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def build_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] {h.metadata['doc_id']} › {h.metadata.get('section_heading', '')}\n{h.text}"
                       for i, h in enumerate(hits, 1))


def claims(answer: str) -> list[tuple[str, list[int]]]:
    # shortcut: regex sentence split and code blocks aren't claims; fine for prose answers, revisit if F6 shows misses.
    prose = re.sub(r"```.*?```", " ", answer, flags=re.S)
    out = []
    for s in re.split(r"(?<=[.!?])\s+|\n+", prose):
        refs = [int(n) for m in REF.findall(s) for n in m.split(",")]
        text = re.sub(r"\s*" + REF.pattern, "", s).strip(" -*")
        if not text.strip(".!? "):
            if refs and out:  # "... pass. [1]": a citation left after the period belongs to the sentence before
                out[-1][1].extend(refs)
            continue
        out.append((text, refs))
    return out


def judge(items: list[tuple[str, list[int]]], hits: list[Hit], call) -> tuple[dict[int, bool], dict | None]:
    """items: (claim, its refs). One judge call for all of them (spec risk: latency and cost); each claim is
    judged against all its cited passages together, so "A [1] and B [2]." isn't failed for being half-supported."""
    used = sorted({r for _, rs in items for r in rs})
    passages = "\n\n".join(f"Passage [{r}]:\n{hits[r - 1].text}" for r in used)
    listing = "\n".join(f"{i}. Claim: {c}\n   Cited: {''.join(f'[{r}]' for r in rs)}" for i, (c, rs) in enumerate(items))
    out, usage = call("judge", JUDGE_SYSTEM, f"{passages}\n\nClaims:\n{listing}", JUDGE_SCHEMA)
    verdicts = {v["id"]: v["supported"] for v in (out or {}).get("verdicts", [])}
    return {i: verdicts.get(i, False) for i in range(len(items))}, usage  # missing verdict = unverified


def retrieval_confidence(hits: list[Hit], weights: dict, mode: str = "hybrid") -> float:
    if hits[0].rerank_score is not None:
        return hits[0].rerank_score
    used = ("dense", "sparse") if mode == "hybrid" else (mode,)  # best possible = rank 1 in every list searched
    return hits[0].rrf_score / (sum(weights[n] for n in used) / (CONFIG["retrieval"]["rrf_k"] + 1))


def _abstain(hits, retrieved, conf, usage, found="", missing="", claims=()):  # hits: only the relevant ones
    docs = list(dict.fromkeys(h.metadata["doc_id"] for h in hits))[: G["suggested_docs"]]
    return {"answer": None, "status": "abstained", "citations": [], "confidence": conf,
            "retrieved": retrieved, "usage": usage, "claims": list(claims),
            "abstention": {"found": found, "missing": missing, "suggested_docs": docs}}


def ask(idx: Index, question: str, mode: str = "hybrid", weights: dict | None = None, top_k: int | None = None,
        verify: bool = True, rerank=cross_encoder, call=llm) -> dict:
    weights = weights or CONFIG["retrieval"]["weights"]
    hits = search(idx, question, mode, weights, rerank, top_k)
    retrieved = [{"chunk_id": h.chunk_id, "doc_id": h.metadata["doc_id"], "section": h.metadata.get("section_heading", ""),
                  "dense_rank": h.dense_rank, "sparse_rank": h.sparse_rank,
                  "rrf_score": h.rrf_score, "rerank_score": h.rerank_score} for h in hits]
    if not hits:
        return _abstain(hits, retrieved, None, [], "No relevant passages were retrieved.", question)
    # Low-relevance chunks cost tokens and invite bad citations; if nothing relevant is left, skip the LLM.
    ctx = [h for h in hits if h.rerank_score is None or h.rerank_score >= G["context_min_score"]]
    if not ctx:
        return _abstain([], retrieved, None, [], "Only low-relevance passages were retrieved.", question)

    out, gen_usage = call("generator", SYSTEM, f"{build_context(ctx)}\n\nQuestion: {question}", ANSWER_SCHEMA)
    usage = [gen_usage]
    if out is None:
        return _abstain(ctx, retrieved, None, usage, missing="The model returned no usable answer.")

    cl = claims(out["answer"])
    valid = lambda r: 1 <= r <= len(ctx)
    cited = [(c, [r for r in dict.fromkeys(rs) if valid(r)]) for c, rs in cl]
    judged = [i for i, (_, rs) in enumerate(cited) if rs]
    ok = {i: True for i in judged}  # verify=False: a valid citation counts as covered
    if verify and judged:
        verdicts, judge_usage = judge([cited[i] for i in judged], ctx, call)
        usage.append(judge_usage)
        ok = {i: verdicts[j] for j, i in enumerate(judged)}

    citations = []
    for r in dict.fromkeys(r for _, rs in cl for r in rs):
        if not valid(r):
            citations.append({"ref": r, "chunk_id": None, "verified": False})
            continue
        # Per ref: verified only if every claim citing it is supported.
        # shortcut: in a jointly supported multi-cite sentence every ref passes; judge per ref if F6's hand labels disagree.
        v = all(ok[i] for i in judged if r in cited[i][1]) if verify else None
        citations.append({"ref": r, "chunk_id": ctx[r - 1].chunk_id, "verified": v})

    covered = sum(ok.values())
    conf = {"retrieval": round(retrieval_confidence(hits, weights, mode), 4),
            "citation_coverage": round(covered / len(cl), 4) if cl else 0.0,
            "completeness": round(min(max(float(out["completeness"]), 0.0), 1.0), 4)}
    conf["composite"] = round(sum(G["confidence_weights"][k] * conf[k] for k in G["confidence_weights"]), 4)

    # Per-claim verdicts (None when verify=False or uncited): F6's judge check and the dashboard read them.
    claim_list = [{"text": c, "refs": rs, "supported": ok.get(i) if verify else None} for i, (c, rs) in enumerate(cited)]
    if conf["composite"] < G["abstain_threshold"]:
        return _abstain(ctx, retrieved, conf, usage, out["found"], out["missing"], claim_list)
    return {"answer": out["answer"], "status": "answered", "citations": citations, "confidence": conf,
            "retrieved": retrieved, "usage": usage, "claims": claim_list, "abstention": None}
