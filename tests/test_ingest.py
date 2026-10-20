from pathlib import Path

import pytest

from rag.ingest import ingest_dir, ingest_file, load, load_processed

FIXTURES = Path(__file__).parent / "fixtures"


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_markdown_headings_and_fences(tmp_path):
    md = "Intro text\n\n# Setup\nRun this:\n```bash\n# not a heading\npip install x\n```\n## Config ##\nmax_retries = 3\n"
    secs = load(write(tmp_path, "a.md", md), "a.md")
    assert [s.heading for s in secs] == ["", "Setup", "Config"]
    assert "# not a heading" in secs[1].text
    assert secs[2].text == "max_retries = 3"


def test_html_strips_scripts_and_uses_h_tags(tmp_path):
    html = ("<html><head><style>p{}</style><script>alert(1)</script></head><body><nav>menu</nav>"
            "<h1>Deploy</h1><p>Promote after smoke tests.</p><pre># shell comment</pre>"
            "<h2>Rollback</h2><p>Use rollback_v2.</p></body></html>")
    secs = load(write(tmp_path, "d.html", html), "d.html")
    assert [s.heading for s in secs] == ["Deploy", "Rollback"]
    text = " ".join(s.text for s in secs)
    assert "alert" not in text and "menu" not in text and "p{}" not in text
    assert "# shell comment" in secs[0].text


def test_pdf_pages():
    secs = load(FIXTURES / "two_pages.pdf", "two_pages.pdf")
    assert [(s.page, s.text) for s in secs] == [(1, "Set max_retries to 5"), (2, "Second page text")]


def test_rejects_bad_doc_id_and_unknown_type(tmp_path):
    md = write(tmp_path, "a.md", "hi")
    for bad in ("../x.md", "/etc/x.md", ""):
        with pytest.raises(ValueError):
            ingest_file(md, bad, tmp_path / "data")
    with pytest.raises(ValueError):
        load(write(tmp_path, "a.docx", "x"), "a.docx")


def test_round_trip_and_dir_skips_unknown(tmp_path):
    src = tmp_path / "src"
    (src / "guides").mkdir(parents=True)
    write(src / "guides", "deploy.md", "# Deploy\nShip it.")
    write(src, "notes.txt", "plain notes")
    write(src, "skip.docx", "x")
    data = tmp_path / "data"
    out = ingest_dir(src, data)
    assert set(out) == {"guides/deploy.md", "notes.txt"}
    assert (data / "raw" / "guides" / "deploy.md").exists()
    assert load_processed("guides/deploy.md", data) == out["guides/deploy.md"]
