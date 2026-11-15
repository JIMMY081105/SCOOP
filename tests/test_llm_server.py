"""Mock/replay-only checks of the serial language HTTP service."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import json
import os
import threading
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

from llm_server.server import HEADER_NAME, make_server
from scoop.language.client import CachedClient, request_key
from scoop.language.protocol import messages_for


SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}
PROMPT = "Original parser prompt\nwith its exact whitespace.  "


@contextmanager
def running(**kwargs):
    server = make_server(port=0, **kwargs)
    worker = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    worker.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)


def send(base, path, body=None, key=None):
    headers = {}
    if key is not None:
        headers[HEADER_NAME] = f"Bearer {key}"
    encoded = None if body is None else json.dumps(body).encode("utf-8")
    if encoded is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=encoded, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=3) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as response:
        return response.code, json.load(response)


def body(*, retry=False):
    return {"model": "test-model", "messages": messages_for(PROMPT, SCHEMA, retry=retry), "temperature": 0, "max_tokens": 100}


class LanguageServerChecks(unittest.TestCase):
    def test_explicit_model_selects_actual_codex_backend(self):
        class ConstructedClient:
            model = "chosen-model"
            exec_invocations = 0

        with patch("llm_server.server.CodexClient", return_value=ConstructedClient()) as constructor:
            server = make_server(port=0, backend="codex", model="chosen-model")
            try:
                constructor.assert_called_once_with(model="chosen-model")
                self.assertEqual(server.model_name, "chosen-model")
                self.assertEqual(server.backend_client.exec_invocations, 0)
            finally:
                server.server_close()

    def test_default_model_preserves_backend_environment_selection(self):
        class ConstructedClient:
            model = None
            exec_invocations = 0

        with patch.dict(os.environ, {"SCOOP_CODEX_MODEL": "from-environment"}):
            with patch("llm_server.server.CodexClient", return_value=ConstructedClient()) as constructor:
                server = make_server(port=0, backend="codex")
                try:
                    constructor.assert_called_once_with(model=None)
                    self.assertIsNone(server.backend_client.model)
                    self.assertEqual(server.model_name, "from-environment")
                    self.assertEqual(server.backend_client.exec_invocations, 0)
                finally:
                    server.server_close()

    def test_replay_true_http_keeps_exact_binding(self):
        key = request_key(PROMPT, SCHEMA)
        client = CachedClient({key: {"ok": True}})
        with running(backend="replay", client=client, model="test-model") as (server, base):
            code, health = send(base, "/health")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")
            code, models = send(base, "/v1/models")
            self.assertEqual(models["data"][0]["id"], "test-model")
            for retry in (False, True):
                code, result = send(base, "/v1/chat/completions", body(retry=retry))
                self.assertEqual(code, 200, result)
                self.assertEqual(json.loads(result["choices"][0]["message"]["content"]), {"ok": True})
                metadata = result["scoop_metadata"]
                self.assertEqual(metadata["request_sha256"], key)
                self.assertEqual(metadata["exec_invocations_delta"], 0)
                self.assertEqual(metadata["total_exec_invocations"], 0)
                self.assertFalse(metadata["cli_internal_retries_visible"])
                self.assertGreaterEqual(metadata["elapsed_s"], 0)
            self.assertEqual(client.last_metadata["request_sha256"], key)
            self.assertEqual(server.stats["completed_requests"], 2)
            self.assertEqual(server.stats["backend_calls"], 2)

    def test_mock_codex_counter_is_delta_of_execs_not_backend_calls(self):
        class MockCodex:
            exec_invocations = 7
            calls = []

            def complete_json(self, prompt, schema, *, tag=""):
                self.calls.append((prompt, deepcopy(schema)))
                self.exec_invocations += 2
                return {"ok": True}

        client = MockCodex()
        with running(backend="codex", client=client, model="test-model") as (server, base):
            self.assertEqual(client.exec_invocations, 7, "starting a server invoked the backend")
            code, result = send(base, "/v1/chat/completions", body())
            self.assertEqual(code, 200)
            self.assertEqual(client.calls, [(PROMPT, SCHEMA)])
            self.assertEqual(result["scoop_metadata"]["exec_invocations_delta"], 2)
            self.assertEqual(result["scoop_metadata"]["total_exec_invocations"], 2)
            self.assertEqual(server.stats["backend_calls"], 1)
            self.assertEqual(server.stats["completed_requests"], 1)

    def test_backend_failure_counts_started_execs_without_echoing_details(self):
        class FailingCodex:
            exec_invocations = 0

            def complete_json(self, prompt, schema, *, tag=""):
                self.exec_invocations += 1
                raise RuntimeError("private backend detail")

        with running(backend="codex", client=FailingCodex(), model="test-model") as (server, base):
            code, result = send(base, "/v1/chat/completions", body())
            self.assertEqual(code, 500)
            self.assertNotIn("private backend detail", json.dumps(result))
            self.assertEqual(result["scoop_metadata"]["exec_invocations_delta"], 1)
            self.assertEqual(server.stats["completed_requests"], 0)
            self.assertEqual(server.stats["failed_backend_calls"], 1)

    def test_replay_cache_miss_never_falls_back(self):
        with running(backend="replay", client=CachedClient({}), model="test-model") as (server, base):
            code, result = send(base, "/v1/chat/completions", body())
            self.assertEqual(code, 500)
            self.assertEqual(result["error"]["code"], "cache_miss")
            self.assertEqual(server.stats["codex_exec_invocations"], 0)
            self.assertEqual(server.stats["backend_calls"], 1)

    def test_invalid_backend_answer_never_becomes_completion(self):
        class InvalidReply:
            def complete_json(self, prompt, schema, *, tag=""):
                return {"unexpected": True}

        with running(backend="replay", client=InvalidReply(), model="test-model") as (server, base):
            code, result = send(base, "/v1/chat/completions", body())
            self.assertEqual(code, 500)
            self.assertNotIn("choices", result)
            self.assertEqual(server.stats["completed_requests"], 0)

    def test_invalid_requests_do_not_reach_backend(self):
        changes = [{"stream": True}, {"stream": "false"}, {"n": 2}, {"n": True}, {"tools": []},
                   {"temperature": 0.5}, {"max_tokens": -1}, {"response_format": {}}, {"model": "unknown"},
                   {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "unused"}}]}]},
                   {"messages": [{"role": "system", "content": "no schema"}, {"role": "user", "content": "text"}]}]
        with running(backend="replay", client=CachedClient({}), model="test-model") as (server, base):
            for change in changes:
                with self.subTest(change=change):
                    request = body()
                    request.update(change)
                    code, result = send(base, "/v1/chat/completions", request)
                    self.assertEqual(code, 400)
                    self.assertEqual(result["error"]["code"], "invalid_request")
            self.assertEqual(server.stats["backend_calls"], 0)

    def test_optional_memory_key_authentication(self):
        # A short, computed unit-test value; no real or random secret is created.
        key = chr(65) + chr(66) + chr(67)
        with running(backend="replay", client=CachedClient({request_key(PROMPT, SCHEMA): {"ok": True}}),
                     model="test-model", api_key=key) as (server, base):
            for path, value in (("/health", None), ("/v1/models", None), ("/v1/chat/completions", body())):
                code, result = send(base, path, value)
                self.assertEqual(code, 401)
                self.assertEqual(result["error"]["code"], "invalid_api_key")
            code, _ = send(base, "/health", key=key + "wrong")
            self.assertEqual(code, 401)
            code, _ = send(base, "/health", key=key)
            self.assertEqual(code, 200)
            code, _ = send(base, "/v1/chat/completions", body(), key=key)
            self.assertEqual(code, 200)
            self.assertEqual(server.stats["backend_calls"], 1)

    def test_unknown_routes_and_invalid_configuration(self):
        with self.assertRaises(ValueError):
            make_server(port=0, backend="other")
        with self.assertRaises(ValueError):
            make_server(port=0, backend="replay")
        with running(backend="replay", client=CachedClient({})) as (_, base):
            code, result = send(base, "/unknown")
            self.assertEqual(code, 404)
            self.assertEqual(result["error"]["code"], "not_found")


if __name__ == "__main__":
    unittest.main()
