"""FR-3: split F1 sections into chunks with one of three strategies, recorded on each chunk."""
import hashlib
import math
import re
import statistics
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.ingest import Section

STRATEGIES = ("fixed", "header", "semantic")
_SENT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    chunk_index: int
    section_heading: str
    page: int | None
    strategy: str
    char_count: int
    content_hash: str
    text: str


def _fixed(text: str, size: int, overlap: int) -> list[str]:
    return [text[i:i + size] for i in range(0, max(len(text) - overlap, 1), size - overlap)]


def _cosine_distance(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return 1 - dot / (math.hypot(*a) * math.hypot(*b) or 1)


def _semantic(doc_sections: list[Section], embed, splitter) -> list[list[str]]:
    """Per section, group sentences; break where neighbour distance is in the doc's top 5%."""
    sents = [[s for s in _SENT.split(sec.text) if s.strip()] for sec in doc_sections]
    vecs = iter(embed([s for ss in sents for s in ss]))  # one embed call per doc
    per_section, all_dists = [], []
    for ss in sents:
        v = [next(vecs) for _ in ss]
        d = [_cosine_distance(a, b) for a, b in zip(v, v[1:])]
        per_section.append((ss, d))
        all_dists += d
    cut = statistics.quantiles(all_dists, n=20, method="inclusive")[-1] if len(all_dists) >= 2 else math.inf
    if all_dists and cut <= min(all_dists):
        cut = math.inf  # uniform distances: no topic change, so don't split every sentence
    out = []
    for ss, d in per_section:
        groups, cur = [], ss[:1]
        for s, dist in zip(ss[1:], d):
            if dist >= cut:
                groups.append(cur)
                cur = []
            cur.append(s)
        if cur:
            groups.append(cur)
        # Oversized groups go through the header splitter so the size cap still holds.
        out.append([p for g in groups for p in splitter.split_text(" ".join(g))])
    return out


def chunk(sections: list[Section], strategy: str, size: int = 1000, overlap: int = 150, embed=None) -> list[Chunk]:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown chunking strategy {strategy!r}")
    if strategy == "semantic" and embed is None:
        raise ValueError("semantic chunking needs an embed function")
    assert size > overlap > 0, "need size > overlap > 0"
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)

    by_doc: dict[str, list[Section]] = {}
    for s in sections:
        by_doc.setdefault(s.doc_id, []).append(s)

    chunks = []
    for doc_id, secs in by_doc.items():
        if strategy == "semantic":
            pieces = _semantic(secs, embed, splitter)
        elif strategy == "header":
            pieces = [splitter.split_text(s.text) for s in secs]
        else:
            pieces = [_fixed(s.text, size, overlap) for s in secs]
        i = 0
        for sec, texts in zip(secs, pieces):
            for text in texts:
                chunks.append(Chunk(
                    chunk_id=f"{doc_id}::{strategy}::{i:04d}", doc_id=doc_id, chunk_index=i,
                    section_heading=sec.heading, page=sec.page, strategy=strategy, char_count=len(text),
                    content_hash="sha256:" + hashlib.sha256(text.encode()).hexdigest(), text=text,
                ))
                i += 1
    return chunks
