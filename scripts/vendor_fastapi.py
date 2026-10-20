"""Rebuild data/sample/fastapi from a FastAPI checkout, inlining {* docs_src *} code includes.

git clone --depth 1 --branch 0.155.0 --filter=blob:none --sparse https://github.com/fastapi/fastapi.git SRC
git -C SRC sparse-checkout set docs/en/docs docs_src
python scripts/vendor_fastapi.py SRC data/sample/fastapi
"""
import re
import shutil
import sys
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
docs = src / "docs/en/docs"
keep_dirs = ["tutorial", "advanced", "deployment", "how-to"]
keep_top = ["index", "features", "async", "python-types", "environment-variables", "virtual-environments",
            "fastapi-cli", "alternatives", "benchmarks", "history-design-future"]
files = [p for d in keep_dirs for p in (docs / d).rglob("*.md")] + [docs / f"{n}.md" for n in keep_top]
anchor = re.compile(r"\s*\{\s*#[\w-]+\s*\}[ \t]*$", re.M)  # MkDocs heading ids: "## Title { #title }"
b64 = re.compile(r"[A-Za-z0-9+/=]{200,}")  # inline base64 images in examples; pure noise for retrieval
inc = re.compile(r"^\{\*\s+(\S+).*?\*\}\s*$", re.M)
missing = 0
def inline(m):
    global missing
    p = (docs.parent / m.group(1)).resolve()
    if not p.is_relative_to(src.resolve()) or not p.is_file():
        missing += 1
        return ""
    # shortcut: inlines the whole example file, ignoring hl[]/ln[] ranges
    return f"```python\n{p.read_text().rstrip()}\n```"
shutil.rmtree(out, ignore_errors=True)
for f in files:
    dst = out / f.relative_to(docs)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(b64.sub("<base64 data omitted>", anchor.sub("", inc.sub(inline, f.read_text()))))
print(len(files), "files,", sum(p.stat().st_size for p in out.rglob("*.md")), "bytes, missing includes:", missing)
