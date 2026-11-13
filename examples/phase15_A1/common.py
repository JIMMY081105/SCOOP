"""Paths and JSON IO for portable A1 workers; no service lookup."""
import json
import os
from pathlib import Path

REPO=Path(__file__).resolve().parents[2]
CONTROL=Path(os.environ['SCOOP_PHASE15_ROOT']).resolve()
ACTIVE=CONTROL/'A1'


def read(path):return json.loads(Path(path).read_text('utf-8'))


def save(path,value):
    from scoop._io import write
    write(Path(path),value)
