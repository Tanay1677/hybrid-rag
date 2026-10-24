"""FR-15 to FR-17: golden set, metrics and experiments 1-4, plus the judge-agreement check.

    uv run python -m rag.evaluate exp1|exp2|exp3|exp4|judge-check [--ids L01,M02]

Writes eval/results/<exp>.json (raw rows, re-scorable without LLM calls) and eval/reports/<exp>.md.
"""
import argparse
import functools
import json
import random
import time
from pathlib import Path

from rag.config import CONFIG, ROOT
from rag.generate import ask, judge
from rag.index import Index
from rag.ingest import load
from rag.llm import llm
from rag.retrieve import Hit, cross_encoder, search

EVAL = ROOT / "eval"
OUT = EVAL  # results/ and reports/ go here; eval/subset/ for --ids runs so tuning never overwrites real results
CORPUS = ROOT / "data" / "sample" / "fastapi"

CORRECT_SYSTEM = """You grade an answer against a reference answer, on a 1-5 scale.
5: fully correct and complete. 4: correct, minor omission. 3: partly correct. 2: mostly wrong or missing the point. 1: wrong.
If the reference says the question is ambiguous, score 4-5 only if the answer names the ambiguity or covers each case."""
CORRECT_SCHEMA = {"type": "object", "properties": {"score": {"type": "integer"}},
                  "required": ["score"], "additionalProperties": False}


@functools.cache
def _headings(doc_id: str) -> set[str]:
    return {s.heading for s in load(CORPUS / doc_id, doc_id)}


def load_golden(path: Path = EVAL / "golden.jsonl", ids: list[str] | None = None) -> list[dict]:
    items = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for it in items:  # a typo'd gold heading would silently score 0, so fail loudly
        for g in it["gold"]:
            if not (CORPUS / g["doc_id"]).exists() or g["section"] not in _headings(g["doc_id"]):
                raise ValueError(f"{it['id']}: no section {g['section']!r} in {g['doc_id']}")
    return [it for it in items if not ids or it["id"] in ids]


def gold_ranks(item: dict, retrieved: list[dict]) -> list[int | None]:
    """1-based rank of the first retrieved chunk in each gold section (None = not in the top k)."""
    return [next((n for n, r in enumerate(retrieved, 1) if (r["doc_id"], r["section"]) == (g["doc_id"], g["section"])),
                 None) for g in item["gold"]]


def _mean(xs):
    xs = list(xs)
    return round(sum(xs) / len(xs), 3) if xs else None


def _median(xs):
    xs = sorted(xs)
    return round(xs[len(xs) // 2], 2) if xs else None


def _p95(xs):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(0.95 * len(xs)))], 2) if xs else None


def summarize(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["type"] != "noanswer"]
    s = {"recall@5": _mean(sum(x is not None for x in r["ranks"]) / len(r["ranks"]) for r in ans),
         "MRR": _mean(1 / min(x for x in r["ranks"] if x) if any(r["ranks"]) else 0 for r in ans)}
    for t in ("lookup", "multihop", "ambiguous"):
        s[f"recall@5 {t}"] = _mean(sum(x is not None for x in r["ranks"]) / len(r["ranks"]) for r in ans if r["type"] == t)
    gen = [r for r in rows if "result" in r]
    if not gen:
        return s
    answered = [r["result"] for r in gen if r["result"]["status"] == "answered"]
    cites = [c for a in answered for c in a["citations"]]
    no = [r for r in gen if r["type"] == "noanswer"]
    yes = [r for r in gen if r["type"] != "noanswer"]
    usage = [u for r in gen for u in r["result"]["usage"] if not u["cached"]]
    s.update({
        "correctness (1-5)": _mean(r["correctness"] for r in yes),
        "faithfulness": _mean(a["confidence"]["citation_coverage"] for a in answered),
        "citation accuracy": round(sum(c["verified"] is True for c in cites) / len(cites), 3) if cites else None,
        "abstention accuracy": _mean(r["result"]["status"] == "abstained" for r in no),
        "false abstention": _mean(r["result"]["status"] == "abstained" for r in yes),
        # shortcut: latency includes free-tier rate-limit waits (SDK retries), so p95 overstates the pipeline; median is the
        # honest number until runs use a paid tier or client-side pacing.
        "median latency s (uncached)": _median(lat := [r["latency"] for r in gen
                                                        if not any(u["cached"] for u in r["result"]["usage"])]),
        "p95 latency s (uncached)": _p95(lat),
        "tokens (uncached)": {m: sum(u["input_tokens"] + u["output_tokens"] for u in usage if u["model"] == m)
                              for m in sorted({u["model"] for u in usage})},
    })
    return s


def correctness(item: dict, result: dict) -> int:
    if result["status"] == "abstained":
        return 1  # an answerable question left unanswered
    out, _ = llm("judge", CORRECT_SYSTEM, f"Question: {item['question']}\nReference: {item['reference']}\n"
                                          f"Answer: {result['answer']}", CORRECT_SCHEMA)
    return min(max(int(out["score"]), 1), 5) if out else 1


def run_retrieval(items, idx, mode, weights=None, rerank=cross_encoder) -> list[dict]:
    rows = []
    for it in items:
        hits = search(idx, it["question"], mode, weights, rerank)
        got = [{"doc_id": h.metadata["doc_id"], "section": h.metadata.get("section_heading", "")} for h in hits]
        rows.append({"id": it["id"], "type": it["type"], "ranks": gold_ranks(it, got)})
    return rows


def run_generation(items, idx, mode, rerank) -> list[dict]:
    rows = []
    for it in items:
        t = time.time()
        res = ask(idx, it["question"], mode, rerank=rerank)
        row = {"id": it["id"], "type": it["type"], "latency": round(time.time() - t, 2), "result": res,
               "ranks": gold_ranks(it, res["retrieved"])}
        if it["type"] != "noanswer":
            row["correctness"] = correctness(it, res)
        rows.append(row)
        print(f"  {it['id']} {res['status']:9} {row['latency']:5.1f}s", flush=True)
    return rows


def _table(summaries: dict[str, dict]) -> str:
    keys = list(dict.fromkeys(k for s in summaries.values() for k in s))
    lines = ["| Metric | " + " | ".join(summaries) + " |", "|---" * (len(summaries) + 1) + "|"]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(str(s.get(k, "–")) for s in summaries.values()) + " |")
    return "\n".join(lines)


def _save(name: str, runs: dict[str, list[dict]], title: str, note: str = ""):
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    (OUT / "reports").mkdir(parents=True, exist_ok=True)
    (OUT / "results" / f"{name}.json").write_text(json.dumps(runs, indent=1))
    report = f"# {title}\n\n{note}\n\n{_table({k: summarize(v) for k, v in runs.items()})}\n"
    (OUT / "reports" / f"{name}.md").write_text(report)
    print(report)


def exp1(items):
    idx = Index(CONFIG["chunking"]["strategy"])
    search(idx, "warm up", "hybrid")  # load bge + cross-encoder first so they don't land in the latency numbers
    runs = {"dense": run_generation(items, idx, "dense", None),
            "sparse": run_retrieval(items, idx, "sparse", rerank=None),
            "hybrid": run_retrieval(items, idx, "hybrid", rerank=None),
            "hybrid+rerank": run_generation(items, idx, "hybrid", cross_encoder)}
    _save("exp1", runs, "Experiment 1: retrieval mode",
          "Generation metrics only for dense (the baseline) and hybrid+rerank (the system); see docs/plans/F6-eval.md.")


def exp2(items):
    runs = {}
    for s in ("fixed", "header", "semantic"):
        idx = Index(s)
        if not idx.col.count():
            raise SystemExit(f"no {s} index: run `uv run python scripts/seed.py {s}`")
        runs[s] = run_retrieval(items, idx, "hybrid")
    _save("exp2", runs, "Experiment 2: chunking strategy (hybrid + rerank)")


def exp3(items):
    idx = Index(CONFIG["chunking"]["strategy"])
    runs = {f"{d}/{round(1 - d, 1)}{' +rerank' if rr else ''}":
            run_retrieval(items, idx, "hybrid", {"dense": d, "sparse": round(1 - d, 1)}, cross_encoder if rr else None)
            for rr in (False, True) for d in (0.5, 0.7, 0.9)}
    _save("exp3", runs, "Experiment 3: fusion weights (dense/sparse)")


def sweep(rows: list[dict], thresholds) -> list[dict]:
    """Re-decide answer/abstain per threshold from stored composites (None = abstained before generating)."""
    out = []
    for t in thresholds:
        abstain = {r["id"]: (c := r["result"]["confidence"]) is None or c["composite"] < t for r in rows}
        no = [abstain[r["id"]] for r in rows if r["type"] == "noanswer"]
        yes = [abstain[r["id"]] for r in rows if r["type"] != "noanswer"]
        acc, false_abs = sum(no) / len(no), sum(yes) / len(yes)
        out.append({"threshold": t, "abstention accuracy": round(acc, 3), "false abstention": round(false_abs, 3),
                    "balanced": round((acc + 1 - false_abs) / 2, 3)})
    return out


def exp4(_items):
    rows = json.loads((OUT / "results" / "exp1.json").read_text())["hybrid+rerank"]
    res = sweep(rows, [round(i * 0.05, 2) for i in range(21)])
    tied = [r for r in res if r["balanced"] == max(x["balanced"] for x in res)]
    best = tied[len(tied) // 2]  # middle of the best plateau: an edge value sits next to a drop
    top = {r["id"]: (r["result"]["retrieved"] or [{}])[0].get("rerank_score") or 0 for r in rows}
    ctx = [{"context_min_score": x,
            "answerable skipped": sum(top[r["id"]] < x for r in rows if r["type"] != "noanswer"),
            "noanswer skipped": sum(top[r["id"]] < x for r in rows if r["type"] == "noanswer")}
           for x in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)]
    md = ["# Experiment 4: abstention thresholds (re-scored from exp1 hybrid+rerank, no LLM calls)", "",
          f"**Best `abstain_threshold`: {best['threshold']}** (balanced accuracy {best['balanced']}). "
          f"Tied range {tied[0]['threshold']}-{tied[-1]['threshold']}; picking its middle. "
          f"Only {sum(r['type'] == 'noanswer' for r in rows)} no-answer items, so accuracy moves in steps of 0.1.", "",
          "| threshold | abstention accuracy | false abstention | balanced |", "|---|---|---|---|"]
    md += [f"| {r['threshold']} | {r['abstention accuracy']} | {r['false abstention']} | {r['balanced']} |" for r in res]
    md += ["", "## `context_min_score` (top rerank score below it = skip the LLM)",
           f"Only values >= the current {CONFIG['generation']['context_min_score']} are fully informative: "
           "items skipped at the current value were never generated.", "",
           "| context_min_score | answerable skipped | noanswer skipped |", "|---|---|---|"]
    md += [f"| {r['context_min_score']} | {r['answerable skipped']} | {r['noanswer skipped']} |" for r in ctx]
    (OUT / "reports" / "exp4.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def judge_check(_items):
    """First run: write 20 claims for blind hand-labelling. After you fill "human": true/false, run again."""
    labels, hidden = EVAL / "judge_check.jsonl", EVAL / "judge_check_llm.json"
    if not labels.exists():
        idx = Index(CONFIG["chunking"]["strategy"])
        runs = json.loads((EVAL / "results" / "exp1.json").read_text())
        pool = [(r["id"], c["text"], cite["chunk_id"]) for run in ("dense", "hybrid+rerank") for r in runs[run]
                for c in r["result"].get("claims", []) if len(c["refs"]) == 1
                for cite in r["result"]["citations"] if cite["ref"] == c["refs"][0] and cite["chunk_id"]]
        rnd = random.Random(0)
        picked = rnd.sample(pool, 20)
        # The system's citations are ~all verified, so real pairs alone can't show the judge saying "no".
        # Swap the passage on 6 pairs for one cited by a different question: plausible-looking but unsupported.
        for n in rnd.sample(range(20), 6):
            qid, claim, _ = picked[n]
            picked[n] = (qid, claim, rnd.choice([p[2] for p in pool if p[0] != qid]))
        ids = list({p[2] for p in picked})
        got = idx.col.get(ids=ids, include=["documents"])
        texts = dict(zip(got["ids"], got["documents"]))  # keyed by returned ids: Chroma doesn't keep request order
        # One production-judge call on exactly these pairs (passage n+1 belongs to claim n).
        hits = [Hit(cid, texts[cid], {}, None, None, 0.0) for _, _, cid in picked]
        verdicts, _ = judge([(claim, [n + 1]) for n, (_, claim, _) in enumerate(picked)], hits, llm)
        with labels.open("w") as f:
            for n, (qid, claim, cid) in enumerate(picked):
                f.write(json.dumps({"n": n, "question": qid, "claim": claim, "passage": texts[cid], "human": None}) + "\n")
        hidden.write_text(json.dumps(verdicts))
        print(f"wrote {len(picked)} pairs to {labels}: set each \"human\" to true/false, then run judge-check again")
        return
    rows = [json.loads(line) for line in labels.read_text().splitlines() if line.strip()]
    bad = [r["n"] for r in rows if not isinstance(r["human"], bool)]  # hand-edited: "True" or null would silently count as disagree
    if bad:
        raise SystemExit(f"pairs {bad} in {labels} need \"human\": true or false (JSON booleans, no quotes)")
    llm_v = {int(k): v for k, v in json.loads(hidden.read_text()).items()}
    agree = sum(r["human"] == llm_v[r["n"]] for r in rows)
    off = [f"#{r['n']} (human {r['human']}, judge {llm_v[r['n']]})" for r in rows if r["human"] != llm_v[r["n"]]]
    md = f"# Judge check\n\nHuman vs LLM judge on {len(rows)} claim-citation pairs: **{agree}/{len(rows)} agree " \
         f"({agree / len(rows):.0%})**.\n\nDisagreements: {', '.join(off) or 'none'}\n"
    (EVAL / "reports" / "judge-check.md").write_text(md)
    print(md)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["exp1", "exp2", "exp3", "exp4", "judge-check"])
    ap.add_argument("--ids", help="comma-separated golden ids, e.g. L01,M02 (for prompt tuning)")
    a = ap.parse_args()
    items = load_golden(ids=a.ids.split(",") if a.ids else None)
    if a.ids:
        OUT = EVAL / "subset"
    {"exp1": exp1, "exp2": exp2, "exp3": exp3, "exp4": exp4, "judge-check": judge_check}[a.cmd](items)
