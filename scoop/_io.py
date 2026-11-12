"""Small UTF-8 JSON and SHA256 utilities with no directory side effects."""

from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def read(path: str | Path) -> Any:
    """Read a JSON document."""
    return json.loads(Path(path).read_text("utf-8-sig"))


def write(path: str | Path, value: Any) -> None:
    """Atomically save a JSON document in the requested output directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", "utf-8"
    )
    os.replace(temporary, path)


def sha(path: str | Path) -> str:
    """Hash a file's exact bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now() -> str:
    """Return an ISO timestamp in UTC."""
    return datetime.now(timezone.utc).isoformat()
