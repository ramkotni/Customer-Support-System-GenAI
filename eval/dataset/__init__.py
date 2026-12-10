"""The golden dataset. `golden_dataset.jsonl` in this folder is the source of
truth; LangSmith holds a synced copy (see `upload.py`)."""
from __future__ import annotations

import json

from eval.config import DATASET_PATH


def load_cases(split: str | None = None) -> list[dict]:
    """Every case, or only those in `split` ("smoke" or "full")."""
    cases = [
        json.loads(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if split:
        cases = [c for c in cases if split in c["metadata"]["split"]]
    return cases
