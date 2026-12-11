"""Hash-chained ledger of the national study. Each event records the hash of the one before it."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path


def _seal(event: dict) -> str:
    body = {key: value for key, value in event.items() if key != "sha256"}
    return sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def read(path: Path) -> list[dict]:
    """Return the events after checking every link of the chain."""
    if not path.exists():
        return []
    events = json.loads(path.read_text(encoding="utf-8"))
    previous = None
    for number, event in enumerate(events):
        if event["index"] != number or event["previous"] != previous or event["sha256"] != _seal(event):
            raise ValueError(f"Ledger chain broken at event {number}")
        previous = event["sha256"]
    return events


def append(path: Path, kind: str, payload: dict) -> dict:
    events = read(path)
    event = {"index": len(events), "utc": datetime.now(timezone.utc).isoformat(), "kind": kind,
             "payload": payload, "previous": events[-1]["sha256"] if events else None}
    event["sha256"] = _seal(event)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps([*events, event], indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(text.encode("utf-8"))
    temporary.replace(path)
    return event
