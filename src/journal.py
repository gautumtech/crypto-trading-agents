"""Append-only decision journal.

Every cycle writes one JSON line per instrument: what the agents said, what the
guard decided, and what the broker did. This is the record you need to audit a
bad trade after the fact, and the dataset you need to tune the prompts.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .config import LOG_DIR


def _default_path() -> Path:
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return LOG_DIR / f"decisions-{day}.jsonl"


def record(entry: dict, path: Path | None = None) -> None:
    path = path or _default_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"ts": datetime.now(timezone.utc).isoformat(), **entry}
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")
