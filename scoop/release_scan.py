"""Scan exactly the publishable Git files for secrets, host paths and size limits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess

MAX_FILE_BYTES = 5_000_000
MAX_FIXTURE_BYTES = 20_000_000


def publishable_files(root: str | Path) -> list[Path]:
    """List tracked and nonignored new files, treating submodules as Git pointers."""
    root = Path(root).resolve()
    process = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        capture_output=True,
        check=True,
    )
    return sorted(
        {
            root / value.decode("utf-8")
            for value in process.stdout.split(b"\0")
            if value and (root / value.decode("utf-8")).is_file()
        }
    )


def scan(root: str | Path, *, files: list[Path] | None = None) -> dict:
    """Return fail-closed findings without printing possible secret values."""
    root = Path(root).resolve()
    paths = files if files is not None else publishable_files(root)
    patterns = {
        "github_credential": re.compile("gh" + "[op]_"),
        "model_credential": re.compile("s" + "k-"),
        "query_credential": re.compile("to" + "ken="),
        "credential_header": re.compile("Author" + "ization"),
        "email": re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        "password_literal": re.compile(
            r"(?i)(?:password|passwd)\s*[:=]\s*['\"][^'\"]+['\"]"
        ),
        "server_credential_literal": re.compile(
            r"(?i)(?:server_key|api_key|access_key)\s*[:=]\s*['\"][A-Za-z0-9_\-]{12,}['\"]"
        ),
    }
    host_paths = re.compile(r"(?:[CDE]:[\\/]|[Cc]:[\\/]+[Uu]sers[\\/]+[Uu]ser)")
    secret_hits, path_hits, large_files = [], [], []
    fixture_bytes = 0
    for path in paths:
        relative = path.relative_to(root).as_posix()
        size = path.stat().st_size
        if relative.startswith("tests/fixtures/"):
            fixture_bytes += size
        if size > MAX_FILE_BYTES:
            large_files.append({"file": relative, "bytes": size})
        # Numeric NPZ witnesses are not credential-bearing text. ZIP headers and
        # compressed float bytes must not be interpreted as character strings.
        if path.suffix.lower() in {".npz", ".png", ".jpg", ".jpeg", ".gif", ".pdf"}:
            continue
        try:
            contents = path.read_text("utf-8-sig")
        except UnicodeDecodeError:
            secret_hits.append({"file": relative, "kind": "unclassified_binary"})
            continue
        for number, line in enumerate(contents.splitlines(), 1):
            for name, pattern in patterns.items():
                if pattern.search(line):
                    secret_hits.append({"file": relative, "line": number, "kind": name})
            if host_paths.search(line):
                path_hits.append({"file": relative, "line": number})
    return dict(
        passed=not secret_hits
        and not path_hits
        and not large_files
        and fixture_bytes <= MAX_FIXTURE_BYTES,
        files_scanned=len(paths),
        secret_hits=secret_hits,
        secret_count=len(secret_hits),
        host_path_hits=path_hits,
        host_path_count=len(path_hits),
        large_files=large_files,
        fixture_bytes=fixture_bytes,
        maximum_file_bytes=MAX_FILE_BYTES,
        maximum_fixture_bytes=MAX_FIXTURE_BYTES,
        scope="Publishable Git blobs, including byte-identical GELATO files; submodule contents are pinned upstream commits",
    )


def main() -> None:
    """Exit nonzero on any release scan violation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path.cwd())
    args = parser.parse_args()
    report = scan(args.root)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
