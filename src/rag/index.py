"""FR-4/5/6: one write path into ChromaDB (dense) and BM25 (sparse), keyed by the same chunk_id."""
import functools
import json
import logging
import os
import re
from dataclasses import asdict
from pathlib import Path

import bm25s
import chromadb
import numpy as np
from bm25s.stopwords import STOPWORDS_EN

from rag.chunking import Chunk
from rag.config import CONFIG, ROOT

log = logging.getLogger(__name__)

_WORD = re.compile(r"\w+(?:[.\-]\w+)*")
_STOP = set(STOPWORDS_EN)
_BATCH = 1000  # below Chroma's max batch size


@functools.cache
def _model():
    from sentence_transformers import SentenceTransformer  # slow import; only when really embedding
    return SentenceTransformer(CONFIG["models"]["embedding"])


def embed(texts: list[str]) -> list[list[float]]:
    return _model().encode(list(texts), normalize_embeddings=True, batch_size=64).tolist()


def tokenize(text: str) -> list[str]:
    """Keep identifiers whole (max_retries, app.get, x-api-key) and also emit their parts."""
    out = []
    for w in _WORD.findall(text.lower()):
        parts = [p for p in re.split(r"[._\-]", w) if p]
        out += [t for t in ([w, *parts] if len(parts) > 1 else [w]) if t not in _STOP]
    return out


def _bm25_text(heading: str, text: str) -> str:
    # Heading terms help BM25; vectors use the text alone, or identical text under different headings stops deduping.
    return f"{heading}\n{text}" if heading else text


class Index:
    def __init__(self, strategy: str, root: Path = ROOT / CONFIG["index"]["dir"], embed=embed):
        self.strategy, self.embed = strategy, embed
        self.dedup = CONFIG["index"]["dedup_cosine"]
        host = os.environ.get("CHROMA_HOST")
        client = (chromadb.HttpClient(host=host, port=int(os.environ.get("CHROMA_PORT", "8000")))
                  if host else chromadb.PersistentClient(path=str(root / "chroma")))
        self.col = client.get_or_create_collection(
            f"chunks_{strategy}", configuration={"hnsw": {"space": CONFIG["index"]["chroma_space"]}})
        self.bm25_dir = root / "bm25" / strategy
        if (self.bm25_dir / "ids.json").exists():
            ids = json.loads((self.bm25_dir / "ids.json").read_text())
            self.sparse = (bm25s.BM25.load(str(self.bm25_dir)) if ids else None, ids)
        else:
            self._rebuild_bm25()

    # (bm25, ids) live in one tuple so a reader in another thread (the API during an ingest) never pairs new ids
    # with the old index; read idx.sparse once, not .bm25 then .bm25_ids.
    @property
    def bm25(self):
        return self.sparse[0]

    @property
    def bm25_ids(self) -> list[str]:
        return self.sparse[1]

    def ids(self) -> set[str]:
        return set(self.col.get(include=[])["ids"])

    def check_sync(self):
        dense, sparse = self.ids(), set(self.bm25_ids)
        if dense != sparse:
            raise RuntimeError(f"index out of sync: {len(dense - sparse)} only in Chroma, {len(sparse - dense)} only in BM25")

    def add(self, chunks: list[Chunk]) -> dict:
        if any(c.strategy != self.strategy for c in chunks):
            raise ValueError(f"chunks must all use strategy {self.strategy!r}")
        for doc_id in {c.doc_id for c in chunks}:  # re-ingest replaces, instead of deduping against itself
            self.col.delete(where={"doc_id": doc_id})
        keep, dups = self._dedup(chunks)
        for i in range(0, len(keep), _BATCH):
            batch = keep[i:i + _BATCH]
            self.col.add(
                ids=[c.chunk_id for c, _ in batch],
                embeddings=[v.tolist() for _, v in batch],
                documents=[c.text for c, _ in batch],
                # Chroma metadata can't hold None, so a missing page is just left out.
                metadatas=[{k: v for k, v in asdict(c).items() if k not in ("chunk_id", "text") and v is not None}
                           for c, _ in batch],
            )
        self._rebuild_bm25()
        return {"added": len(keep), "duplicates": dups}

    def delete(self, doc_id: str) -> int:
        n = len(self.col.get(where={"doc_id": doc_id}, include=[])["ids"])
        self.col.delete(where={"doc_id": doc_id})
        self._rebuild_bm25()
        return n

    def _dedup(self, chunks):
        """Skip chunks with cosine > threshold against stored chunks or earlier chunks in this batch."""
        if not chunks:
            return [], []
        vecs = np.asarray(self.embed([c.text for c in chunks]), dtype=float)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        stored = np.zeros(len(chunks))
        if self.col.count():
            res = self.col.query(query_embeddings=vecs.tolist(), n_results=1, include=["distances"])
            stored = 1 - np.array([d[0] for d in res["distances"]])  # cosine distance = 1 - similarity
        keep, dups = [], []
        for i, c in enumerate(chunks):
            batch_sim = max((float(vecs[j] @ vecs[i]) for j in keep), default=0.0)
            if max(stored[i], batch_sim) > self.dedup:
                dups.append(c.chunk_id)
                log.info("skipped near-duplicate %s", c.chunk_id)
            else:
                keep.append(i)
        return [(chunks[i], vecs[i]) for i in keep], dups

    def _rebuild_bm25(self):
        # shortcut: full rebuild on every write (bm25s has no incremental update); fine for a few thousand chunks.
        got = self.col.get(include=["documents", "metadatas"])
        bm25 = None
        self.bm25_dir.mkdir(parents=True, exist_ok=True)
        if got["ids"]:
            bm25 = bm25s.BM25()
            bm25.index([tokenize(_bm25_text(m.get("section_heading", ""), d))
                        for d, m in zip(got["documents"], got["metadatas"])], show_progress=False)
            bm25.save(str(self.bm25_dir))
        self.sparse = (bm25, got["ids"])
        (self.bm25_dir / "ids.json").write_text(json.dumps(self.bm25_ids))
        self.check_sync()
