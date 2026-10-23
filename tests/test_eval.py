import json

import pytest

from rag.evaluate import gold_ranks, load_golden, summarize, sweep
from rag.generate import retrieval_confidence
from rag.retrieve import Hit

GOLD = [{"doc_id": "a.md", "section": "A"}, {"doc_id": "b.md", "section": "B"}]


def ret(*pairs):
    return [{"doc_id": d, "section": s} for d, s in pairs]


def test_recall_and_mrr():
    multihop = {"type": "multihop", "gold": GOLD}
    ranks = gold_ranks(multihop, ret(("x.md", "X"), ("x.md", "Y"), ("a.md", "A"), ("a.md", "A")))
    assert ranks == [3, None]
    s = summarize([{"type": "multihop", "ranks": ranks}, {"type": "lookup", "ranks": [1]},
                   {"type": "noanswer", "ranks": []}])
    assert s["recall@5"] == pytest.approx((0.5 + 1) / 2) and s["MRR"] == pytest.approx((1 / 3 + 1) / 2, abs=1e-3)
    assert s["recall@5 multihop"] == 0.5


def test_golden_validation_rejects_unknown_section(tmp_path):
    bad = tmp_path / "g.jsonl"
    bad.write_text(json.dumps({"id": "X1", "type": "lookup", "question": "q", "reference": "r",
                               "gold": [{"doc_id": "tutorial/cors.md", "section": "No Such Heading"}]}))
    with pytest.raises(ValueError, match="X1"):
        load_golden(bad)
    assert len(load_golden()) == 50  # the real golden set validates


def gen_row(id_, type_, composite, cached=False, latency=1.0):
    conf = None if composite is None else {"composite": composite, "citation_coverage": 1.0}
    status = "abstained" if composite is None or composite < 0.5 else "answered"
    return {"id": id_, "type": type_, "ranks": [1] if type_ != "noanswer" else [], "latency": latency, "correctness": 5,
            "result": {"status": status, "confidence": conf, "citations": [], "retrieved": [],
                       "usage": [{"model": "m", "input_tokens": 1, "output_tokens": 1, "cached": cached}]}}


def test_threshold_sweep():
    rows = [gen_row("L1", "lookup", 0.9), gen_row("L2", "lookup", 0.4),
            gen_row("N1", "noanswer", 0.3), gen_row("N2", "noanswer", None)]
    r = {x["threshold"]: x for x in sweep(rows, [0.2, 0.5, 0.95])}
    assert (r[0.2]["abstention accuracy"], r[0.2]["false abstention"]) == (0.5, 0.0)
    assert (r[0.5]["abstention accuracy"], r[0.5]["false abstention"]) == (1.0, 0.5)
    assert r[0.95]["false abstention"] == 1.0


def test_latency_p95_ignores_cached():
    rows = [gen_row("L1", "lookup", 0.9, latency=2.0), gen_row("L2", "lookup", 0.9, cached=True, latency=0.1)]
    assert summarize(rows)["p95 latency s (uncached)"] == 2.0


def test_dense_only_confidence_reaches_one():
    w = {"dense": 0.7, "sparse": 0.3}
    hit = Hit("c", "t", {}, 1, None, 0.7 / 61)
    assert retrieval_confidence([hit], w, "dense") == pytest.approx(1.0)
    assert retrieval_confidence([Hit("c", "t", {}, 1, 1, 1 / 61)], w, "hybrid") == pytest.approx(1.0)
