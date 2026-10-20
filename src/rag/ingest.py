"""FR-1/FR-2: load .md/.txt/.html/.pdf into plaintext sections and keep raw + processed copies."""
import json
import logging
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader
from pypdf.errors import PdfReadError

log = logging.getLogger(__name__)

_HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")
_FENCE = ("```", "~~~")


@dataclass
class Section:
    doc_id: str
    heading: str
    page: int | None
    text: str


def _clean(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text.replace("\r\n", "\n")).strip()


def _split_markdown(text: str, doc_id: str) -> list[Section]:
    sections, heading, buf, in_fence = [], "", [], False
    for line in text.replace("\r\n", "\n").split("\n"):
        if line.lstrip().startswith(_FENCE):
            in_fence = not in_fence
        m = None if in_fence else _HEADING.match(line)
        if m:
            sections.append(Section(doc_id, heading, None, _clean("\n".join(buf))))
            heading, buf = m.group(1), []
        else:
            buf.append(line)
    sections.append(Section(doc_id, heading, None, _clean("\n".join(buf))))
    return [s for s in sections if s.text]


def _html_to_markdown(raw: bytes) -> str:
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()
    # Fence <pre> so a "# comment" inside code is not read as a heading.
    for pre in soup.find_all("pre"):
        pre.replace_with(f"\n```\n{pre.get_text()}\n```\n")
    for h in soup.find_all(re.compile(r"^h[1-6]$")):
        h.replace_with(f"\n# {h.get_text(' ', strip=True)}\n")
    # shortcut: "\n" separator puts inline tags on their own lines; fine for retrieval, revisit if chunks read badly.
    return soup.get_text("\n")


def _load_pdf(path: Path, doc_id: str) -> list[Section]:
    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise ValueError(f"{path}: encrypted PDF")
        pages = [p.extract_text() or "" for p in reader.pages]
    except PdfReadError as e:
        raise ValueError(f"{path}: unreadable PDF ({e})") from e
    # shortcut: PDFs get no heading detection; add font-size heuristics if the corpus has PDFs.
    sections = [Section(doc_id, "", i, _clean(t)) for i, t in enumerate(pages, 1)]
    return [s for s in sections if s.text]


def load(path: Path, doc_id: str) -> list[Section]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _load_pdf(path, doc_id)
    if ext in (".html", ".htm"):
        return _split_markdown(_html_to_markdown(path.read_bytes()), doc_id)
    if ext == ".md":
        return _split_markdown(path.read_text(encoding="utf-8", errors="replace"), doc_id)
    if ext == ".txt":
        text = _clean(path.read_text(encoding="utf-8", errors="replace"))
        return [Section(doc_id, "", None, text)] if text else []
    raise ValueError(f"{path}: unsupported file type {ext!r}")


def _safe_path(base: Path, doc_id: str) -> Path:
    # doc_id comes from upload filenames (F7), so keep it inside base.
    p = Path(doc_id)
    target = (base / p).resolve()
    if not doc_id or p.is_absolute() or ".." in p.parts or not target.is_relative_to(base.resolve()):
        raise ValueError(f"invalid doc_id {doc_id!r}")
    return target


def ingest_file(path: Path, doc_id: str, data_dir: Path = Path("data")) -> list[Section]:
    raw = _safe_path(data_dir / "raw", doc_id)
    processed = _safe_path(data_dir / "processed", doc_id + ".json")
    sections = load(path, doc_id)
    raw.parent.mkdir(parents=True, exist_ok=True)
    if path.resolve() != raw:
        shutil.copyfile(path, raw)
    processed.parent.mkdir(parents=True, exist_ok=True)
    processed.write_text(json.dumps([asdict(s) for s in sections], indent=1))
    return sections


def ingest_dir(root: Path, data_dir: Path = Path("data")) -> dict[str, list[Section]]:
    out = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        doc_id = path.relative_to(root).as_posix()
        try:
            out[doc_id] = ingest_file(path, doc_id, data_dir)
        except ValueError as e:
            log.warning("skipped %s", e)
    return out


def load_processed(doc_id: str, data_dir: Path = Path("data")) -> list[Section]:
    path = _safe_path(data_dir / "processed", doc_id + ".json")
    return [Section(**d) for d in json.loads(path.read_text())]
