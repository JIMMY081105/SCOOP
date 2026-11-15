"""Text-only JSON extraction over an OpenAI-compatible HTTP chat service."""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request

from jsonschema import Draft202012Validator, ValidationError

from scoop.language.client import request_key
from scoop.language.protocol import messages_for

MAX_REPLY_BYTES = 2_000_000


class OpenAIClientError(RuntimeError):
    """A failed language request; no other backend is tried."""


class OpenAIHTTPError(OpenAIClientError):
    """An HTTP status failure with a machine-readable status code."""

    def __init__(self, status_code: int, path: str):
        self.status_code = status_code
        super().__init__(f"Language service returned HTTP {status_code} for {path}")


def _nonfinite(value: str):
    raise ValueError("Nonfinite JSON numbers are not allowed")


def _answer_object(content: str) -> dict:
    """Accept one JSON object, optionally inside one Markdown JSON fence."""
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) < 3 or lines[0].strip().lower() not in ("```", "```json") or lines[-1].strip() != "```":
            raise ValueError("The answer must contain exactly one JSON object")
        text = "\n".join(lines[1:-1]).strip()
    result = json.loads(text, parse_constant=_nonfinite)
    if not isinstance(result, dict):
        raise ValueError("The answer must be a JSON object")
    return result


class OpenAIChatClient:
    """Use schema-in-prompt chat, with one retry for an invalid JSON answer."""

    def __init__(self, url: str = "http://127.0.0.1:8774", model: str | None = None,
                 api_key: str | None = None, timeout: float = 120.0, max_tokens: int = 4096):
        if not isinstance(url, str) or not url.strip():
            raise ValueError("A language service URL is required")
        if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        self.url = url.rstrip("/")
        if self.url.endswith("/v1"):
            self.url = self.url[:-3]
        self.api_key, self.timeout, self.max_tokens = api_key, timeout, max_tokens
        self._model = model
        self.last_metadata: dict = {}

    def _request(self, method: str, path: str, body: dict | None = None, *, timeout: float | None = None) -> dict:
        data = None if body is None else json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        request = urllib.request.Request(self.url + path, data=data, method=method, headers={"Content-Type": "application/json"})
        if self.api_key:
            request.add_header("Author" + "ization", "Bearer " + self.api_key)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout if timeout is None else timeout) as response:
                raw = response.read(MAX_REPLY_BYTES + 1)
        except urllib.error.HTTPError as error:
            status = error.code
            error.close()
            raise OpenAIHTTPError(status, path) from None
        except (urllib.error.URLError, OSError, TimeoutError):
            raise OpenAIClientError("Cannot reach the configured language service") from None
        if len(raw) > MAX_REPLY_BYTES:
            raise OpenAIClientError("The language response exceeds the size limit")
        try:
            result = json.loads(raw, parse_constant=_nonfinite)
        except (ValueError, UnicodeError):
            raise OpenAIClientError("The language service returned invalid HTTP JSON") from None
        if not isinstance(result, dict):
            raise OpenAIClientError("The language response must be a JSON object")
        return result

    def models(self) -> list[str]:
        """Return the model IDs advertised by the service."""
        response = self._request("GET", "/v1/models", timeout=min(self.timeout, 10.0))
        data = response.get("data")
        if not isinstance(data, list) or any(not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"] for item in data):
            raise OpenAIClientError("The service returned an invalid model list")
        return [item["id"] for item in data]

    @property
    def model(self) -> str:
        """Resolve an omitted model once, from the first advertised ID."""
        if self._model is None:
            identifiers = self.models()
            if not identifiers:
                raise OpenAIClientError("The language service lists no model")
            self._model = identifiers[0]
        if not isinstance(self._model, str) or not self._model:
            raise OpenAIClientError("The configured model ID must be a nonempty string")
        return self._model

    def health(self) -> dict:
        """Read /health; a 404 alone falls back to verifying the model endpoint."""
        try:
            return self._request("GET", "/health", timeout=min(self.timeout, 10.0))
        except OpenAIHTTPError as error:
            if error.status_code != 404:
                raise
            identifiers = self.models()
            if not identifiers:
                raise OpenAIClientError("The language service lists no model")
            if self._model is None:
                self._model = identifiers[0]
            return {"status": "ok", "model": self.model}

    def complete_json(self, prompt: str, schema: dict, *, tag: str = "") -> dict:
        """Return a schema-valid object or fail explicitly after at most two answers."""
        Draft202012Validator.check_schema(schema)
        binding = request_key(prompt, schema)
        model = self.model
        started = time.perf_counter()
        for attempt in range(2):
            self.last_metadata = {"backend": "openai", "request_sha256": binding, "model": model,
                                  "tag": tag, "attempt": attempt + 1, "http_requests": attempt + 1}
            response = self._request("POST", "/v1/chat/completions", {
                "model": model, "messages": messages_for(prompt, schema, retry=attempt > 0),
                "temperature": 0.0, "n": 1, "max_tokens": self.max_tokens})
            self.last_metadata["elapsed_s"] = time.perf_counter() - started
            metadata = response.get("scoop_metadata")
            if isinstance(metadata, dict):
                self.last_metadata["server_metadata"] = metadata
            choices = response.get("choices")
            if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
                raise OpenAIClientError("The language service returned no single chat answer")
            choice = choices[0]
            message = choice.get("message")
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                raise OpenAIClientError("The language service returned a nontext answer")
            try:
                if choice.get("finish_reason") not in (None, "stop"):
                    raise ValueError("The answer did not finish normally")
                answer = _answer_object(message["content"])
                Draft202012Validator(schema).validate(answer)
            except (ValueError, ValidationError):
                if attempt == 0:
                    continue
                raise OpenAIClientError("The language answer failed JSON schema validation after two attempts") from None
            return answer
        raise OpenAIClientError("Structured language extraction failed")
