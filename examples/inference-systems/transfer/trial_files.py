"""Use an optional local run directory for replay. Never overwrite an observation."""

import json
import os
from pathlib import Path

DATA = Path(
    os.environ.get("TRANSFER_RUN", Path(__file__).resolve().parents[1] / "results/transfer")
)


def save(path, record):
    text = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as f:
        f.write(text)
