"""Fail if any checksum-bound original file changed or disappeared."""
from pathlib import Path
import argparse
import hashlib
import json


def check(root, expected):
    root = Path(root)
    return [name for name, digest in expected.items() if not (root / name).is_file()
            or hashlib.sha256((root / name).read_bytes()).hexdigest() != digest]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--baseline", required=True, type=Path)
    a = p.parse_args()
    changed = check(a.root, json.loads(a.baseline.read_text(encoding="utf-8"))["sha256"])
    print(json.dumps(dict(passed=not changed, changed=changed)))
    raise SystemExit(bool(changed))
