"""Validate CLI invocation/error handling with a fake process, never a live model."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from scoop.language.client import CodexClient, DISABLED_FEATURES

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["ok"],
    "properties": {"ok": {"type": "boolean"}},
}


def test_adapter_isolates_request_and_retries_only_schema_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    requests = []

    def fake(argv, **kwargs):
        if argv[1] == "--version":
            return subprocess.CompletedProcess(argv, 0, "codex-cli 0.165.0", "")
        requests.append((argv, kwargs))
        assert (
            argv[1] == "exec"
            and "--ephemeral" in argv
            and "--skip-git-repo-check" in argv
        )
        assert argv[argv.index("-s") + 1] == "read-only"
        assert kwargs["input"] == "request"
        assert Path(kwargs["cwd"]).resolve() != Path.cwd().resolve()
        assert set(Path(kwargs["cwd"]).iterdir()) == set()
        assert "--ignore-user-config" in argv
        assert "project_doc_max_bytes=0" in argv and 'web_search="disabled"' in argv
        assert set(
            argv[index + 1] for index, value in enumerate(argv) if value == "--disable"
        ) == set(DISABLED_FEATURES)
        assert all(
            name not in kwargs["env"]
            for name in [
                "CODEX_APP_TOOLS_PIPE_PATH",
                "CODEX_MCP_NODE_PATH",
                "CODEX_SESSION_ID",
                "CODEX_THREAD_ID",
            ]
        )
        answer = {} if len(requests) == 1 else {"ok": True}
        Path(argv[argv.index("-o") + 1]).write_text(json.dumps(answer), "utf-8")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr("scoop.language.client.subprocess.run", fake)
    client = CodexClient(executable="fake-codex", cache_dir=tmp_path)
    assert client.complete_json("request", SCHEMA) == {"ok": True}
    assert len(requests) == 2
    assert client.complete_json("request", SCHEMA) == {"ok": True}
    assert len(requests) == 2 and client.last_metadata["cached"] is True


def test_adapter_rejects_tool_activity_even_with_valid_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake(argv, **kwargs):
        if argv[1] == "--version":
            return subprocess.CompletedProcess(argv, 0, "codex-cli 0.165.0", "")
        Path(argv[argv.index("-o") + 1]).write_text('{"ok":true}', "utf-8")
        return subprocess.CompletedProcess(
            argv, 0, json.dumps({"item": {"type": "command_execution"}}), ""
        )

    monkeypatch.setattr("scoop.language.client.subprocess.run", fake)
    with pytest.raises(RuntimeError, match="Unexpected tool item"):
        CodexClient(executable="fake-codex").complete_json("request", SCHEMA)


def test_adapter_prefers_explicit_runtime_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from scoop.language.client import resolve_command

    native = tmp_path / "native-cli.exe"
    native.write_bytes(b"not executed")
    monkeypatch.delenv("SCOOP_CODEX_EXECUTABLE", raising=False)
    monkeypatch.delenv("SGP_CODEX_EXECUTABLE", raising=False)
    monkeypatch.setenv("CODEX_APP_RUNTIME_CLI_PATH", str(native))
    assert resolve_command() == [str(native.resolve())]


def test_adapter_reports_structured_cli_error_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    count = []

    def fake(argv, **kwargs):
        if argv[1] == "--version":
            return subprocess.CompletedProcess(argv, 0, "codex-cli 0.165.0", "")
        count.append(1)
        return subprocess.CompletedProcess(
            argv, 1, json.dumps({"type": "error", "message": "model_not_found"}), ""
        )

    monkeypatch.setattr("scoop.language.client.subprocess.run", fake)
    with pytest.raises(RuntimeError, match="model_not_found"):
        CodexClient(executable="fake-codex").complete_json("request", SCHEMA)
    assert len(count) == 1


def test_adapter_rejects_unsupported_old_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(argv, **kwargs):
        assert argv[1] == "--version"
        return subprocess.CompletedProcess(argv, 0, "codex-cli 0.155.0", "")

    monkeypatch.setattr("scoop.language.client.subprocess.run", fake)
    with pytest.raises(RuntimeError, match="0.165.0"):
        CodexClient(executable="fake-codex").complete_json("request", SCHEMA)
