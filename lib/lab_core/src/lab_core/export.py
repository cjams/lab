"""Helpers for locating repo paths and exporting experiment data to website/public/data/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def repo_root() -> Path:
    """Return the root directory of the lab repository."""
    return Path(__file__).resolve().parents[4]


def export_viz_json(name: str, payload: Any, *, indent: int = 2) -> Path:
    """Write a JSON payload to ``website/public/data/<name>.json`` for interactive figures."""
    slug = name.removesuffix(".json")
    out_dir = repo_root() / "website" / "public" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{slug}.json"
    out_path.write_text(json.dumps(payload, indent=indent) + "\n", encoding="utf-8")
    return out_path
