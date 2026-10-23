"""Index the sample corpus for one chunking strategy: `uv run python scripts/seed.py [fixed|header|semantic]`.

Skips if that strategy's index already has chunks (delete `.index/` to rebuild).
"""
import sys
import time

from rag.chunking import chunk
from rag.config import CONFIG, ROOT
from rag.index import Index, embed
from rag.ingest import ingest_dir

strategy = sys.argv[1] if len(sys.argv) > 1 else CONFIG["chunking"]["strategy"]
idx = Index(strategy)
if idx.col.count():
    sys.exit(f"{strategy}: already indexed ({idx.col.count()} chunks)")

t = time.time()
docs = ingest_dir(ROOT / "data" / "sample" / "fastapi", ROOT / "data")
c = CONFIG["chunking"]
chunks = chunk([s for secs in docs.values() for s in secs], strategy, c["chunk_size"], c["overlap"],
               embed=embed if strategy == "semantic" else None)
r = idx.add(chunks)
print(f"{strategy}: {len(docs)} docs, {len(chunks)} chunks, {r['added']} added, "
      f"{len(r['duplicates'])} duplicates, {time.time() - t:.0f}s")
