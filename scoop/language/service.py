"""Run the frozen hard-constraint extractor through an interchangeable client."""

from __future__ import annotations

import copy
import hashlib

from scoop.language.client import JSONClient
from scoop.language.factory import make_client
from scoop.language.extract import (
    TEMPLATE,
    graph_summary,
    prompt,
    rule_v3,
    schema,
    with_graph,
)


def task_schema(graph: object) -> dict:
    """Retain the frozen schema while accepting node IDs from a new local graph."""
    result = copy.deepcopy(schema())
    identifiers = sorted(node["id"] for node in graph.data["nodes"])
    result["properties"]["carried"]["anyOf"][0]["enum"] = identifiers
    result["properties"]["destination"]["properties"]["target"]["anyOf"][0]["enum"] = (
        identifiers
    )
    result["properties"]["regions"]["items"]["properties"]["target"]["enum"] = (
        identifiers
    )
    return result


def extract_instruction(
    instruction: str,
    graph: object,
    *,
    client: JSONClient | None = None,
    parser: str = "llm",
) -> dict:
    """Extract hard constraints without reading task outcomes or repairing answers."""
    if parser == "rule":
        answer = rule_v3(instruction, graph)
    elif parser == "llm":
        client = client or make_client()
        answer = client.complete_json(
            prompt(instruction, graph_summary(graph)),
            task_schema(graph),
            tag="task_extract",
        )
    else:
        raise ValueError("Parser must be rule or llm")
    return dict(
        answer=answer,
        compiled=with_graph(answer, graph),
        template_sha256=hashlib.sha256(TEMPLATE.encode()).hexdigest(),
        parser=parser,
    )
