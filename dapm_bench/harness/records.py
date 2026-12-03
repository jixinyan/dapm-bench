"""What a HexaShell episode leaves behind: its records' result.json, and the tokens one says it used."""

from __future__ import annotations

import json
from pathlib import Path


def agent_results(folder: Path) -> list[dict]:
    """HexaShell's result.json of each episode record under ``folder`` (newest last)."""
    out = []
    for path in sorted(Path(folder).glob("*/result.json"), key=lambda p: p.stat().st_mtime):
        try:
            out.append(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    return out


def tokens(result: dict) -> int:
    t = result.get("tokens") or {}
    return int(t.get("prompt") or 0) + int(t.get("completion") or 0)   # reasoning is part of completion
