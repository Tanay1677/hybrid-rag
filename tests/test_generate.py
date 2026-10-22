import pytest

import rag.generate as gen
from rag.generate import ask, claims
from rag.retrieve import Hit

HITS = [Hit(f"d{i}.md::header::0000", f"passage {i}", {"doc_id": f"d{i}.md", "section_heading": "H"},
            i, None, 0.01, 0.9) for i in (1, 2, 3)]


class Fake:
    """Fake `llm`: canned generator output; the judge supports only claims mentioning 'true'."""
    def __init__(self, answer, completeness=1.0):
        self.out = None if answer is None else {"answer": answer, "completeness": completeness,
                                                "found": "f", "missing": "m"}
        self.calls = []

    def __call__(self, role, system, user, schema):
        self.calls.append((role, user))
        if role == "generator":
            return self.out, {"model": role}
        claims = [l.split("Claim: ", 1)[1] for l in user.splitlines() if "Claim: " in l]
        return {"verdicts": [{"id": i, "supported": "true" in c} for i, c in enumerate(claims)]}, {"model": role}


@pytest.fixture
def hits(monkeypatch):
    box = {"hits": HITS}
    monkeypatch.setattr(gen, "search", lambda *a, **k: box["hits"])
    return box


def test_claims_parsing():
    text = "Use Depends [1]. It is cached [1][2].\n```python\nx = 1  # not a claim.\n```\nAlso [1, 3] works. No cite here. Late cite. [2]"
    assert claims(text) == [("Use Depends.", [1]), ("It is cached.", [1, 2]), ("Also works.", [1, 3]),
                            ("No cite here.", []), ("Late cite.", [2])]


def test_verified_flags_and_one_judge_call(hits):
    fake = Fake("This is true [1]. This is false [2].")
    r = ask(None, "q", call=fake)
    assert r["status"] == "answered"
    assert [(c["ref"], c["chunk_id"], c["verified"]) for c in r["citations"]] == [
        (1, HITS[0].chunk_id, True), (2, HITS[1].chunk_id, False)]
    assert r["confidence"]["citation_coverage"] == 0.5 and r["confidence"]["retrieval"] == 0.9
    judge_calls = [c for c in fake.calls if c[0] == "judge"]
    assert len(judge_calls) == 1 and judge_calls[0][1].count("Claim: ") == 2


def test_ref_out_of_range_is_flagged(hits):
    r = ask(None, "q", call=Fake("This is true [1]. Made up true [9]."))
    assert {"ref": 9, "chunk_id": None, "verified": False} in r["citations"]


def test_abstains_on_empty_index_and_low_confidence(hits):
    hits["hits"] = []
    fake = Fake("unused")
    r = ask(None, "q", call=fake)
    assert r["status"] == "abstained" and r["answer"] is None and fake.calls == []
    hits["hits"] = HITS
    r = ask(None, "q", call=Fake("This is false [1].", completeness=0.0))  # 0.4*0.9 + 0 + 0 < 0.5
    assert r["status"] == "abstained" and r["abstention"]["suggested_docs"] == ["d1.md", "d2.md", "d3.md"]
    assert r["abstention"]["missing"] == "m" and r["confidence"]["composite"] == pytest.approx(0.36)


def test_verify_false_skips_judge(hits):
    fake = Fake("Anything [1]. Uncited.")
    r = ask(None, "q", verify=False, call=fake)
    assert len(fake.calls) == 1 and r["citations"][0]["verified"] is None
    assert r["confidence"]["citation_coverage"] == 0.5


def test_generator_refusal_abstains(hits):
    r = ask(None, "q", call=Fake(None))
    assert r["status"] == "abstained" and r["confidence"] is None


def test_low_score_chunks_dropped_or_skip_llm(hits):
    low = Hit("d4.md::header::0000", "noise", {"doc_id": "d4.md"}, 4, None, 0.001, 0.001)
    hits["hits"] = HITS[:1] + [low]
    fake = Fake("This is true [1].")
    ask(None, "q", call=fake)
    assert "noise" not in fake.calls[0][1] and "passage 1" in fake.calls[0][1]
    hits["hits"] = [low]
    fake = Fake("unused")
    r = ask(None, "q", call=fake)
    assert r["status"] == "abstained" and fake.calls == [] and r["abstention"]["suggested_docs"] == []


def test_multi_cite_sentence_judged_once_against_all_its_passages(hits):
    fake = Fake("Half from one true [1] and half from the other [2].")
    r = ask(None, "q", call=fake)
    judge_user = [u for role, u in fake.calls if role == "judge"][0]
    assert judge_user.count("Claim: ") == 1 and "Cited: [1][2]" in judge_user
    assert [c["verified"] for c in r["citations"]] == [True, True] and r["confidence"]["citation_coverage"] == 1.0
