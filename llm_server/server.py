"""Serve the existing JSONClient backend through a small OpenAI-shaped text API.

HTTP handling uses the standard library and processes one request at a time.
The schema travels in a text system message. Unpacking it preserves the exact
original (prompt, schema) pair used by existing request_key and replay caches.
"""

from __future__ import annotations

import argparse
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import os
from pathlib import Path
import time
import uuid

from jsonschema import Draft202012Validator, SchemaError, ValidationError

from scoop.language.client import CachedClient, CodexClient, request_key
from scoop.language.protocol import unpack_messages


MAX_BODY_BYTES = 2_000_000
HEADER_NAME = "Author" + "ization"
COUNTER_UNIT = "codex exec invocations"


class RequestError(ValueError):
    """A supported endpoint received unsupported or malformed input."""


def _invalid_constant(value: str):
    raise RequestError("Nonfinite JSON numbers are not supported.")


def _decode_request(body: object, model: str) -> tuple[str, dict]:
    """Validate the small supported OpenAI text request without altering it."""
    if not isinstance(body, dict):
        raise RequestError("The request must be a JSON object.")
    if body.get("model") != model:
        raise RequestError("The requested model is not served here.")
    if "stream" in body and body["stream"] is not False:
        raise RequestError("Streaming is not supported.")
    if "n" in body and (type(body["n"]) is not int or body["n"] != 1):
        raise RequestError("Exactly one completion is supported.")
    for name in ("tools", "tool_choice", "functions", "function_call", "response_format", "audio", "modalities"):
        if name in body:
            raise RequestError("Tools, response formats, audio and image modalities are not supported.")
    temperature = body.get("temperature", 0.0)
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature != 0:
        raise RequestError("Only temperature=0 is supported by this fixed backend.")
    for name in ("max_tokens", "max_completion_tokens"):
        if name in body and (type(body[name]) is not int or body[name] <= 0):
            raise RequestError("Completion size hints must be positive integers.")
    try:
        prompt, schema = unpack_messages(body.get("messages"))
        Draft202012Validator.check_schema(schema)
    except (ValueError, SchemaError, TypeError) as error:
        raise RequestError("Use valid text-only SCOOP schema messages.") from error
    return prompt, schema


def make_server(host: str = "127.0.0.1", port: int = 8774, *, backend: str = "codex",
                client=None, replay_cache: str | Path | None = None, model: str | None = None,
                api_key: str | None = None) -> HTTPServer:
    """Create the serial local server; constructing it never invokes a model.

    ``client`` supports test injection. Production codex uses CodexClient
    directly, avoiding environment-selected client/server recursion.
    """
    if backend not in ("codex", "replay"):
        raise ValueError("backend must be codex or replay")
    if api_key is not None and not isinstance(api_key, str):
        raise ValueError("The API key must be text or absent")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ValueError("model must be a nonempty string")
    if client is None:
        if backend == "codex":
            client = CodexClient(model=model)
        else:
            if replay_cache is None:
                raise ValueError("replay backend requires --replay-cache")
            from scoop.language.factory import load_cached_responses
            client = CachedClient(load_cached_responses(Path(replay_cache)))
    if backend == "codex":
        model_name = model or getattr(client, "model", None) or os.environ.get("SCOOP_CODEX_MODEL", "gpt-6.1-sol")
    else:
        model_name = model or "scoop-replay"
    stats = dict(backend_calls=0, completed_requests=0, failed_backend_calls=0,
                 codex_exec_invocations=0, rejected_requests=0)

    def metadata(delta: int = 0, elapsed: float = 0.0, key: str | None = None) -> dict:
        return dict(backend=backend, request_sha256=key, exec_invocations_delta=delta,
                    total_exec_invocations=stats["codex_exec_invocations"], counter_unit=COUNTER_UNIT,
                    cli_internal_retries_visible=False, elapsed_s=elapsed,
                    backend_calls=stats["backend_calls"], completed_requests=stats["completed_requests"],
                    failed_backend_calls=stats["failed_backend_calls"])

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "scoop-text-service/1"

        def send_json(self, status: int, payload: dict) -> None:
            data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
            self.close_connection = True

        def error(self, status: int, code: str, message: str, extra: dict | None = None) -> None:
            payload = {"error": {"message": message, "type": code, "code": code}}
            if extra is not None:
                payload["scoop_metadata"] = extra
            self.send_json(status, payload)

        def authorised(self) -> bool:
            if not api_key:
                return True
            expected = f"Bearer {api_key}".encode("utf-8")
            received = self.headers.get(HEADER_NAME, "").encode("utf-8")
            if hmac.compare_digest(received, expected):
                return True
            stats["rejected_requests"] += 1
            self.error(401, "invalid_api_key", "The API key is missing or incorrect.")
            return False

        def do_GET(self) -> None:
            if not self.authorised():
                return
            if self.path.rstrip("/") == "/health":
                self.send_json(200, dict(status="ok", backend=backend, model=model_name,
                                         stats=dict(stats), counter_unit=COUNTER_UNIT,
                                         cli_internal_retries_visible=False))
            elif self.path.rstrip("/") == "/v1/models":
                self.send_json(200, dict(object="list", data=[dict(id=model_name, object="model", owned_by="local")]))
            else:
                self.error(404, "not_found", "This endpoint is not served here.")

        def do_POST(self) -> None:
            if not self.authorised():
                return
            if self.path.rstrip("/") != "/v1/chat/completions":
                self.error(404, "not_found", "This endpoint is not served here.")
                return
            try:
                length = int(self.headers.get("Content-Length", "-1"))
                if length < 0 or length > MAX_BODY_BYTES:
                    raise RequestError("A bounded Content-Length is required.")
                if self.headers.get("Transfer-Encoding"):
                    raise RequestError("Transfer encoding is not supported.")
                self.connection.settimeout(10.0)
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise RequestError("The request body is incomplete.")
                body = json.loads(raw, parse_constant=_invalid_constant)
                prompt, schema = _decode_request(body, model_name)
            except (ValueError, TypeError, OSError):
                stats["rejected_requests"] += 1
                self.error(400, "invalid_request", "Use a bounded JSON request with valid SCOOP text-only schema messages; streaming, images and tools are unsupported.")
                return
            began = time.perf_counter()
            before = getattr(client, "exec_invocations", 0)
            stats["backend_calls"] += 1
            key = request_key(prompt, schema)
            try:
                if backend == "codex" and (type(before) is not int or before < 0 or not hasattr(client, "exec_invocations")):
                    raise RuntimeError("The codex backend invocation counter is unavailable.")
                answer = client.complete_json(prompt, schema, tag="http_text_service")
                Draft202012Validator(schema).validate(answer)
                if not isinstance(answer, dict):
                    raise ValidationError("An object completion is required.")
                text = json.dumps(answer, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            except Exception as error:
                # Do not echo backend text, prompts, headers, CLI stdout or stderr.
                after = getattr(client, "exec_invocations", before)
                delta = max(0, after - before) if type(after) is type(before) is int else 0
                stats["codex_exec_invocations"] += delta
                stats["failed_backend_calls"] += 1
                code = "cache_miss" if isinstance(error, LookupError) else "backend_failed"
                message = "The replay cache has no answer for this exact request." if code == "cache_miss" else "The configured backend could not return a schema-valid JSON object."
                self.error(500, code, message, metadata(delta, time.perf_counter() - began, key))
                return
            after = getattr(client, "exec_invocations", before)
            delta = max(0, after - before) if type(after) is type(before) is int else 0
            stats["codex_exec_invocations"] += delta
            stats["completed_requests"] += 1
            self.send_json(200, dict(id="chatcmpl-" + uuid.uuid4().hex, object="chat.completion",
                                     created=int(time.time()), model=model_name,
                                     choices=[dict(index=0, message=dict(role="assistant", content=text), finish_reason="stop")],
                                     scoop_metadata=metadata(delta, time.perf_counter() - began, key)))

        def log_message(self, format: str, *args) -> None:
            # No access logging: paths, headers and backend exceptions may contain secrets.
            pass

    server = HTTPServer((host, port), Handler)
    server.stats = stats
    server.model_name = model_name
    server.backend_client = client
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8774)
    parser.add_argument("--backend", choices=("codex", "replay"), default="codex")
    parser.add_argument("--replay-cache", type=Path)
    parser.add_argument("--model", default=None, help="Codex model to invoke, or the replay model identifier")
    parser.add_argument("--api-key", default=os.environ.get("SCOOP_LM_API_KEY"), help="optional key, read only into memory")
    args = parser.parse_args()
    try:
        server = make_server(args.host, args.port, backend=args.backend, replay_cache=args.replay_cache,
                             model=args.model, api_key=args.api_key)
    except (ValueError, OSError) as error:
        parser.error(f"Cannot create the configured service ({type(error).__name__}).")
    print(f"SCOOP text service ({args.backend}) on http://{args.host}:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
