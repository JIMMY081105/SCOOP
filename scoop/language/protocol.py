"""Text-only schema envelopes that preserve the original parser request binding."""

from __future__ import annotations

import json

SCHEMA_PREFIX = (
    "Return exactly one JSON object matching this JSON Schema. Do not use tools.\n"
    "SCOOP_JSON_SCHEMA_V1\n"
)
RETRY_MESSAGE = "The previous answer did not match the JSON schema. Return a corrected JSON object only."


def messages_for(prompt: str, schema: dict, *, retry: bool = False) -> list[dict]:
    """Put the schema in a system message while retaining the exact user prompt."""
    if not isinstance(prompt, str) or not isinstance(schema, dict):
        raise ValueError("A text prompt and a schema object are required")
    encoded = json.dumps(schema, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    result = [{"role": "system", "content": SCHEMA_PREFIX + encoded}, {"role": "user", "content": prompt}]
    if retry:
        result.append({"role": "system", "content": RETRY_MESSAGE})
    return result


def _nonfinite(value: str):
    raise ValueError("Nonfinite JSON numbers are not allowed")


def unpack_messages(messages: object) -> tuple[str, dict]:
    """Read this minimal text protocol without changing the prompt or schema."""
    if not isinstance(messages, list) or len(messages) not in (2, 3):
        raise ValueError("Use the SCOOP text-only schema message protocol")
    if any(not isinstance(message, dict) or not isinstance(message.get("content"), str) for message in messages):
        raise ValueError("Only string text messages are supported")
    system, user = messages[:2]
    if system.get("role") != "system" or user.get("role") != "user" or not system["content"].startswith(SCHEMA_PREFIX):
        raise ValueError("A SCOOP schema system message and one original user prompt are required")
    if len(messages) == 3 and messages[2] != {"role": "system", "content": RETRY_MESSAGE}:
        raise ValueError("The optional retry message must use the fixed schema correction text")
    schema = json.loads(system["content"][len(SCHEMA_PREFIX):], parse_constant=_nonfinite)
    if not isinstance(schema, dict):
        raise ValueError("The schema must be a JSON object")
    return user["content"], schema
