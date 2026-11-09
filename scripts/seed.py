"""Index the sample corpus for one chunking strategy: `uv run python scripts/seed.py [fixed|header|semantic]`.

Skips if that strategy's index already has chunks (delete `.index/` to rebuild).
"""
import os
import sys
import time
import urllib.error
import urllib.request

from rag.chunking import chunk
from rag.config import CONFIG, ROOT
from rag.index import Index, embed
from rag.ingest import ingest_dir

# Compose starts the seed after Chroma's container starts; wait for its HTTP API to be ready.
if host := os.environ.get("CHROMA_HOST"):
    for attempt in range(60):
        try:
            with urllib.request.urlopen(f"http://{host}:{os.environ.get('CHROMA_PORT', '8000')}/api/v2/heartbeat", timeout=2):
                break
        except (urllib.error.URLError, TimeoutError):
            if attempt == 59:
                raise
            time.sleep(1)

strategy = sys.argv[1] if len(sys.argv) > 1 else CONFIG["chunking"]["strategy"]
idx = Index(strategy)
if idx.col.count():
    idx.check_sync()
    print(f"{strategy}: already indexed ({idx.col.count()} chunks)")
    sys.exit(0)

t = time.time()
docs = ingest_dir(ROOT / "data" / "sample" / "fastapi", ROOT / "data")
c = CONFIG["chunking"]
chunks = chunk([s for secs in docs.values() for s in secs], strategy, c["chunk_size"], c["overlap"],
               embed=embed if strategy == "semantic" else None)
r = idx.add(chunks)
print(f"{strategy}: {len(docs)} docs, {len(chunks)} chunks, {r['added']} added, "
      f"{len(r['duplicates'])} duplicates, {time.time() - t:.0f}s")
