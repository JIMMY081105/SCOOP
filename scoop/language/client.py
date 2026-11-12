"""Replaceable structured-language clients with a default Codex CLI adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any, Protocol, runtime_checkable

from jsonschema import Draft202012Validator, ValidationError


@runtime_checkable
class JSONClient(Protocol):
    """Implement this interface to replace the language backend."""

    def complete_json(self, prompt: str, schema: dict, *, tag: str = "") -> dict:
        """Return a schema-valid JSON object or raise an explicit error."""
        ...


def request_key(prompt: str, schema: dict) -> str:
    """Hash the exact prompt and schema for deterministic cache lookup."""
    payload = json.dumps(
        [prompt, schema], ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class CachedClient:
    """Replay supplied responses; cache misses never contact a language service."""

    responses: dict[str, dict]
    last_metadata: dict[str, Any] = field(default_factory=dict, init=False)

    def complete_json(self, prompt: str, schema: dict, *, tag: str = "") -> dict:
        """Validate and replay the response bound to this exact request."""
        key = request_key(prompt, schema)
        if key not in self.responses:
            raise LookupError(f"No cached response for request {key}")
        answer = json.loads(json.dumps(self.responses[key]))
        Draft202012Validator(schema).validate(answer)
        self.last_metadata = {"cached": True, "request_sha256": key, "tag": tag}
        return answer


@dataclass
class CodexClient:
    """Invoke Codex in an empty temporary directory using structured output."""

    model: str | None = None
    effort: str | None = None
    executable: str | None = None
    timeout: float = 120.0
    cache_dir: Path | None = None
    last_metadata: dict[str, Any] = field(default_factory=dict, init=False)

    def complete_json(self, prompt: str, schema: dict, *, tag: str = "") -> dict:
        """Use a cache hit or run the CLI; retry a schema failure once."""
        Draft202012Validator.check_schema(schema)
        model = self.model or os.environ.get("SCOOP_CODEX_MODEL", "gpt-6.1-sol")
        effort = self.effort or os.environ.get("SCOOP_CODEX_EFFORT", "low")
        key = hashlib.sha256(
            json.dumps([model, effort, request_key(prompt, schema)]).encode()
        ).hexdigest()
        cached = (
            Path(self.cache_dir) / f"{key}.json" if self.cache_dir is not None else None
        )
        if cached is not None and cached.is_file():
            record = json.loads(cached.read_text("utf-8"))
            if record.get("request_sha256") != request_key(prompt, schema):
                raise ValueError("Language cache request binding mismatch")
            Draft202012Validator(schema).validate(record["answer"])
            self.last_metadata = dict(record["metadata"], cached=True)
            return record["answer"]
        executable = (
            self.executable
            or os.environ.get("SCOOP_CODEX_EXECUTABLE")
            or os.environ.get("SGP_CODEX_EXECUTABLE")
            or shutil.which("codex")
        )
        if not executable:
            raise FileNotFoundError("Install Codex CLI or set SCOOP_CODEX_EXECUTABLE")
        version = subprocess.run(
            [executable, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=True,
        ).stdout.strip()
        parsed_version = re.search(r"(\d+)\.(\d+)\.(\d+)", version)
        if parsed_version is None or tuple(map(int, parsed_version.groups())) < (
            0,
            165,
            0,
        ):
            raise RuntimeError(
                "The frozen CLI adapter requires Codex CLI 0.165.0 or newer"
            )
        for attempt in range(2):
            with tempfile.TemporaryDirectory(prefix="scoop-language-") as folder:
                directory = Path(folder)
                schema_path, output_path = (
                    directory / "schema.json",
                    directory / "answer.json",
                )
                schema_path.write_text(json.dumps(schema), "utf-8")
                argv = [
                    executable,
                    "exec",
                    "--ephemeral",
                    "--skip-git-repo-check",
                    "--json",
                    "-s",
                    "read-only",
                    "-C",
                    str(directory),
                    "--output-schema",
                    str(schema_path),
                    "-o",
                    str(output_path),
                    "-m",
                    model,
                    "-c",
                    f"model_reasoning_effort={effort}",
                    "-",
                ]
                tick = time.monotonic()
                process = subprocess.run(
                    argv,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=self.timeout,
                    cwd=directory,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                self.last_metadata = {
                    "cached": False,
                    "model": model,
                    "effort": effort,
                    "executable": executable,
                    "cli_version": version,
                    "elapsed_s": time.monotonic() - tick,
                    "attempt": attempt + 1,
                    "tag": tag,
                    "request_sha256": request_key(prompt, schema),
                }
                if process.returncode:
                    errors = []
                    for line in process.stdout.splitlines():
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if event.get("type") in ("error", "turn.failed"):
                            errors.append(
                                event.get("message") or event.get("error") or event
                            )
                    raise RuntimeError(
                        f"Codex exited {process.returncode}: {errors or process.stderr[-1500:]}"
                    )
                if not output_path.is_file():
                    raise RuntimeError(
                        "Codex completed without its structured output file"
                    )
                try:
                    answer = json.loads(output_path.read_text("utf-8"))
                    Draft202012Validator(schema).validate(answer)
                except (json.JSONDecodeError, ValidationError):
                    if attempt == 0:
                        continue
                    raise
                if cached is not None:
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    cached.write_text(
                        json.dumps(
                            {
                                "request_sha256": request_key(prompt, schema),
                                "answer": answer,
                                "metadata": self.last_metadata,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        "utf-8",
                    )
                return answer
        raise RuntimeError("Structured extraction failed")
