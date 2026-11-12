"""Parse the frozen rule grammar for the supported placement sentence templates."""

from __future__ import annotations
from typing import Any
import re


def parse_template(instruction: Any) -> Any:
    """Parse template using the frozen runtime contract."""
    tasks = []
    for part in re.split("\\s+and\\s+", instruction):
        part = re.sub(
            "^(Please\\s+)?(move|place|put|carry|push)\\s+",
            "",
            part.strip(),
            flags=re.I,
        ).rstrip(".")
        match = re.fullmatch(
            "(?:the )?(.+?)\\s+(on|above|in|next to)\\s+(?:the )?(.+)", part, re.I
        )
        if not match:
            raise ValueError("unsupported registered instruction syntax: " + part)
        obj, rel, target = match.groups()
        tasks.append(
            dict(
                object_words=obj.strip(),
                relation="top" if rel in ("on", "above") else rel,
                target_words=target.strip(),
            )
        )
    return tasks
