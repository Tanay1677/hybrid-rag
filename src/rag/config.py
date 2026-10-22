import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())

# Minimal .env support (KEY=value lines); a variable already set in the environment wins.
if (ROOT / ".env").exists():
    for k, _, v in (l.partition("=") for l in (ROOT / ".env").read_text().splitlines() if "=" in l and not l.startswith("#")):
        os.environ.setdefault(k.strip(), v.strip().strip("\"'"))
