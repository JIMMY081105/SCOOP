"""Real local HTTP boundaries, explicit backend errors and Codex invocation counts."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import subprocess
import threading
import urllib.error

import pytest

from scoop.language.client import CachedClient, CodexClient, request_key
from scoop.language.factory import load_cached_responses, make_client
from scoop.language.openai_client import OpenAIChatClient, OpenAIClientError, OpenAIHTTPError
from scoop.language.protocol import messages_for, unpack_messages

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["ok"], "properties": {"ok": {"type": "boolean"}}}


@contextmanager
def http_service(answers, *, health_status=200, post_status=200, models_status=200):
    observed = {"posts": [], "models": 0, "health": 0}

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body):
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                observed["health"] += 1
                self.send(health_status, {"status": "ok"})
            elif self.path == "/v1/models":
                observed["models"] += 1
                self.send(models_status, {"data": [{"id": "first-model"}, {"id": "second-model"}]})
            else:
                self.send(404, {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            observed["posts"].append(body)
            content = answers[min(len(observed["posts"]) - 1, len(answers) - 1)]
            self.send(post_status, {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                                    "scoop_metadata": {"backend": "fixture", "exec_invocations_delta": 0}})

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", observed
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_chat_preserves_exact_request_binding_without_structured_output_field():
    prompt = "Original prompt with spaces  \n中文\n"
    with http_service(['```json\n{"ok":true}\n```']) as (url, observed):
        client = OpenAIChatClient(url + "/v1/")
        assert client.health()["status"] == "ok"
        assert client.complete_json(prompt, SCHEMA, tag="fixture") == {"ok": True}
    body, = observed["posts"]
    assert observed["models"] == 1 and body["model"] == "first-model"
    assert "response_format" not in body
    unpacked_prompt, unpacked_schema = unpack_messages(body["messages"])
    assert unpacked_prompt == prompt and unpacked_schema == SCHEMA
    assert client.last_metadata["request_sha256"] == request_key(prompt, SCHEMA)
    assert client.last_metadata["server_metadata"]["exec_invocations_delta"] == 0


def test_chat_retries_a_schema_failure_once_with_the_same_original_binding():
    with http_service(['{"ok":"wrong"}', '{"ok":true}']) as (url, observed):
        client = OpenAIChatClient(url, model="explicit")
        assert client.complete_json("exact request", SCHEMA) == {"ok": True}
    assert len(observed["posts"]) == 2 and observed["models"] == 0
    assert [unpack_messages(body["messages"]) for body in observed["posts"]] == [("exact request", SCHEMA)] * 2
    assert len(observed["posts"][0]["messages"]) == 2 and len(observed["posts"][1]["messages"]) == 3
    assert client.last_metadata["attempt"] == 2


@pytest.mark.parametrize("content", ['{"wrong":true}', "not json", "[1,2]", '{"ok":NaN}'])
def test_chat_rejects_two_invalid_answers_without_inventing_a_result(content):
    with http_service([content]) as (url, observed):
        client = OpenAIChatClient(url, model="explicit")
        with pytest.raises(OpenAIClientError, match="after two attempts"):
            client.complete_json("request", SCHEMA)
    assert len(observed["posts"]) == 2


@pytest.mark.parametrize("status", [401, 500])
def test_chat_http_failures_are_explicit_and_never_retry_or_fall_back(status, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("A backend fallback must not run")

    monkeypatch.setattr(CodexClient, "complete_json", forbidden)
    with http_service(['{"ok":true}'], post_status=status) as (url, observed):
        with pytest.raises(OpenAIHTTPError) as failed:
            OpenAIChatClient(url, model="explicit").complete_json("request", SCHEMA)
    assert failed.value.status_code == status and len(observed["posts"]) == 1


def test_health_falls_back_to_models_only_for_404():
    with http_service(['{"ok":true}'], health_status=404) as (url, observed):
        assert OpenAIChatClient(url).health() == {"status": "ok", "model": "first-model"}
    assert observed["health"] == observed["models"] == 1
    with http_service(['{"ok":true}'], health_status=404) as (url, observed):
        assert OpenAIChatClient(url, model="explicit").health() == {"status": "ok", "model": "explicit"}
    assert observed["models"] == 1  # An explicit model must not turn a bare 404 into health.
    with http_service(['{"ok":true}'], health_status=401) as (url, observed):
        with pytest.raises(OpenAIHTTPError):
            OpenAIChatClient(url).health()
    assert observed["models"] == 0


@pytest.mark.parametrize("models_status", [404, 500])
def test_health_404_with_explicit_model_requires_a_working_model_endpoint(models_status):
    with http_service(['{"ok":true}'], health_status=404, models_status=models_status) as (url, observed):
        with pytest.raises(OpenAIHTTPError) as failed:
            OpenAIChatClient(url, model="explicit").health()
    assert failed.value.status_code == models_status and observed["models"] == 1


def test_unreachable_chat_service_does_not_retry(monkeypatch):
    calls = []

    def unreachable(*args, **kwargs):
        calls.append(1)
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("scoop.language.openai_client.urllib.request.urlopen", unreachable)
    with pytest.raises(OpenAIClientError, match="Cannot reach"):
        OpenAIChatClient(model="explicit").complete_json("request", SCHEMA)
    assert len(calls) == 1


@pytest.mark.parametrize("messages", [
    [], [{"role": "user", "content": "ordinary chat"}],
    [{"role": "system", "content": "schema"}, {"role": "user", "content": [{"type": "image_url"}]}],
    messages_for("prompt", SCHEMA) + [{"role": "system", "content": "unknown correction"}],
])
def test_protocol_rejects_unbound_or_nontext_requests(messages):
    with pytest.raises(ValueError):
        unpack_messages(messages)


def test_factory_default_matches_the_existing_codex_defaults(monkeypatch):
    monkeypatch.delenv("SCOOP_LM_BACKEND", raising=False)
    actual, expected = make_client(), CodexClient()
    assert type(actual) is CodexClient and actual == expected
    assert actual.exec_invocations == 0
    with pytest.raises(TypeError):
        CodexClient(exec_invocations=1)


def test_factory_openai_uses_only_the_explicit_backend_configuration(monkeypatch):
    monkeypatch.setenv("SCOOP_LM_BACKEND", "openai")
    monkeypatch.setenv("SCOOP_LM_URL", "http://127.0.0.1:12345/v1")
    monkeypatch.setenv("SCOOP_LM_MODEL", "configured")
    monkeypatch.delenv("SCOOP_LM_API_KEY", raising=False)
    client = make_client()
    assert type(client) is OpenAIChatClient and client.url == "http://127.0.0.1:12345"
    assert client.model == "configured" and client.api_key is None


def test_factory_cached_lookup_is_exact_and_cache_miss_has_no_fallback(monkeypatch, tmp_path):
    path = tmp_path / "responses.json"
    path.write_text(json.dumps({"responses": {request_key("request", SCHEMA): {"ok": True}}}), "utf-8")
    monkeypatch.setenv("SCOOP_LM_BACKEND", "cached")
    monkeypatch.setenv("SCOOP_LM_CACHE", str(path))
    client = make_client()
    assert isinstance(client, CachedClient) and client.complete_json("request", SCHEMA) == {"ok": True}
    with pytest.raises(LookupError):
        client.complete_json("request ", SCHEMA)


def test_factory_rejects_missing_cache_unknown_backend_and_bad_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("SCOOP_LM_BACKEND", "cached")
    monkeypatch.delenv("SCOOP_LM_CACHE", raising=False)
    with pytest.raises(ValueError, match="explicit cache"):
        make_client()
    with pytest.raises(FileNotFoundError):
        make_client(cache_path=tmp_path / "missing.json")
    monkeypatch.setenv("SCOOP_LM_BACKEND", "unknown")
    with pytest.raises(ValueError, match="Unknown"):
        make_client()
    path = tmp_path / "bad.json"
    path.write_text('{"responses":{"not-a-hash":{}}}', "utf-8")
    with pytest.raises(ValueError, match="SHA256"):
        load_cached_responses(path)


@pytest.mark.parametrize("contents", ['{"responses":{},"responses":{}}', '{"responses":{"x":{"value":NaN}}}'])
def test_factory_rejects_ambiguous_or_nonfinite_cache_json(tmp_path, contents):
    path = tmp_path / "ambiguous.json"
    path.write_text(contents, "utf-8")
    with pytest.raises(ValueError):
        load_cached_responses(path)


def test_codex_counter_excludes_version_and_cache_hits_but_counts_schema_retry(monkeypatch, tmp_path):
    calls = []

    def process(argv, **kwargs):
        if argv[1] == "--version":
            return subprocess.CompletedProcess(argv, 0, "codex-cli 0.169.0", "")
        calls.append(1)
        Path(argv[argv.index("-o") + 1]).write_text(json.dumps({} if len(calls) == 1 else {"ok": True}), "utf-8")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr("scoop.language.client.subprocess.run", process)
    client = CodexClient(executable="fixture", cache_dir=tmp_path)
    assert client.complete_json("unchanged prompt", SCHEMA) == {"ok": True}
    assert client.exec_invocations == 2
    cache_file, = tmp_path.glob("*.json")
    stored = json.loads(cache_file.read_text("utf-8"))
    assert set(stored) == {"request_sha256", "answer", "metadata"}
    assert "exec_invocations" not in stored["metadata"]
    assert client.complete_json("unchanged prompt", SCHEMA) == {"ok": True}
    assert client.exec_invocations == 2
    cached_client = CodexClient(executable="fixture", cache_dir=tmp_path)
    assert cached_client.complete_json("unchanged prompt", SCHEMA) == {"ok": True}
    assert cached_client.exec_invocations == 0 and len(calls) == 2


@pytest.mark.parametrize("mode,expected", [("old_version", 0), ("timeout", 1), ("process_error", 1)])
def test_codex_counter_records_exec_failures_without_counting_preflight(monkeypatch, mode, expected):
    def process(argv, **kwargs):
        if argv[1] == "--version":
            version = "0.155.0" if mode == "old_version" else "0.169.0"
            return subprocess.CompletedProcess(argv, 0, "codex-cli " + version, "")
        if mode == "timeout":
            raise subprocess.TimeoutExpired(argv, 1)
        return subprocess.CompletedProcess(argv, 1, '{"type":"error","message":"fixture failure"}', "")

    monkeypatch.setattr("scoop.language.client.subprocess.run", process)
    client = CodexClient(executable="fixture")
    with pytest.raises((RuntimeError, subprocess.TimeoutExpired)):
        client.complete_json("request", SCHEMA)
    assert client.exec_invocations == expected
