"""Choose an explicit language backend while retaining Codex as the default."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re

from scoop.language.client import CachedClient, CodexClient, JSONClient


def _nonfinite(value: str):
    raise ValueError("Nonfinite JSON numbers are not allowed in a language cache")


def _unique_object(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON keys are not allowed in a language cache")
        result[key] = value
    return result


def load_cached_responses(path: str | Path) -> dict[str, dict]:
    """Load a declared {responses: {original_request_sha256: answer}} JSON file."""
    value = json.loads(Path(path).read_text("utf-8-sig"), parse_constant=_nonfinite, object_pairs_hook=_unique_object)
    if not isinstance(value, dict) or set(value) != {"responses"} or not isinstance(value["responses"], dict):
        raise ValueError("A language cache must be an object containing a responses map")
    records = value["responses"]
    if any(not isinstance(key, str) or re.fullmatch(r"[0-9a-f]{64}", key) is None or not isinstance(answer, dict) for key, answer in records.items()):
        raise ValueError("Cache entries require original request SHA256 keys and object answers")
    return records


def make_client(*, cache_path: str | Path | None = None) -> JSONClient:
    """Use SCOOP_LM_BACKEND, with no automatic fallback between backends."""
    backend = os.environ.get("SCOOP_LM_BACKEND", "codex")
    if backend == "codex":
        return CodexClient()
    if backend == "openai":
        from scoop.language.openai_client import OpenAIChatClient

        return OpenAIChatClient(url=os.environ.get("SCOOP_LM_URL", "http://127.0.0.1:8774"),
                                model=os.environ.get("SCOOP_LM_MODEL") or None,
                                api_key=os.environ.get("SCOOP_LM_API_KEY") or None)
    if backend == "cached":
        source = cache_path if cache_path is not None else os.environ.get("SCOOP_LM_CACHE")
        if not source:
            raise ValueError("SCOOP_LM_CACHE must name an explicit cache file for the cached backend")
        return CachedClient(load_cached_responses(source))
    raise ValueError(f"Unknown SCOOP_LM_BACKEND {backend!r}; use codex, openai or cached")
