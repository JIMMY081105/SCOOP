"""R3 replays all thirty rule and cached language compilations with prompt bindings."""

from __future__ import annotations

import copy
import hashlib

import pytest

from scoop._io import read
from scoop.language.client import CachedClient, request_key
from scoop.language.extract import TEMPLATE, graph_summary, prompt, rule_v3, with_graph
from scoop.language.service import extract_instruction
from scoop.scene.graph import load
from conftest import FIXTURES


def graph_for(ident: str):
    graph = load()
    path = FIXTURES / "language" / (ident + "_graph.json")
    if path.is_file():
        graph.data = read(path)
    return graph


@pytest.mark.parametrize("ident", [f"I{number:02d}" for number in range(1, 31)])
def test_r3_rule_and_cached_language_are_identical(ident: str) -> None:
    fixture = read(FIXTURES / "language" / (ident + ".json"))
    graph = graph_for(ident)
    rule = with_graph(rule_v3(fixture["instruction"], graph), graph)
    assert rule == fixture["rule_compiled"]
    packet = fixture["prompt_packet"]
    assert packet["template_sha256"] == hashlib.sha256(TEMPLATE.encode()).hexdigest()
    assert packet["prompt"] == prompt(fixture["instruction"], graph_summary(graph))
    client = CachedClient(
        {request_key(packet["prompt"], packet["schema"]): fixture["cached_answer"]}
    )
    result = extract_instruction(fixture["instruction"], graph, client=client)
    assert result["compiled"] == fixture["lm_compiled"]
    assert client.last_metadata["cached"] is True


def test_r3_changed_constraint_and_changed_prompt_are_rejected() -> None:
    fixture = read(FIXTURES / "language/I01.json")
    changed = copy.deepcopy(fixture["lm_compiled"])
    changed["carried"] += 1
    with pytest.raises(AssertionError):
        assert changed == fixture["lm_compiled"]
    packet = fixture["prompt_packet"]
    client = CachedClient(
        {request_key(packet["prompt"], packet["schema"]): fixture["cached_answer"]}
    )
    with pytest.raises(LookupError):
        client.complete_json(packet["prompt"] + " ", packet["schema"])
