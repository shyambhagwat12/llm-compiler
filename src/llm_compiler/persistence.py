"""JSONL/JSON persistence utilities. No database, just files."""

import json
import os
from pathlib import Path
from typing import Any


def write_jsonl(path: str, records: list[dict]) -> int:
    """Write a list of dicts as JSONL. Returns count written."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for record in records:
            f.write(json.dumps(record, default=str) + "\n")
    return len(records)


def read_jsonl(path: str) -> list[dict]:
    """Read JSONL file into a list of dicts."""
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_json(path: str, data: Any) -> None:
    """Write a single JSON object to a file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


def read_json(path: str) -> Any:
    """Read a JSON file."""
    with open(path) as f:
        return json.load(f)


def ensure_dir(path: str) -> str:
    """Ensure directory exists and return the path."""
    os.makedirs(path, exist_ok=True)
    return path
