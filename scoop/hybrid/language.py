"""Extract soft preferences separately from the frozen hard-task contract."""

from __future__ import annotations

import copy
import hashlib
import json

from jsonschema import Draft202012Validator

from scoop.language.client import JSONClient
from scoop.language.factory import make_client
from scoop.language.extract import TEMPLATE, graph_summary, prompt, with_graph
from scoop.language.service import task_schema

PREFERENCE_TEMPLATE = (
    "Extract only optional motion preferences into preferences. Never turn a hard "
    "keepout, slow, low, upright, destination or carried-object requirement into a "
    "preference. kind=speed,direction,distance; sign=1 or -1; magnitude=a_bit,default,much. "
    "For direction, target is the positive axis forward,right,up; left is sign=-1,target=right. "
    "Axes are robot-base +x,+y,+z, not camera axes. For distance target is an exact object "
    "name; sign=1 means farther, -1 closer. Speed may optionally name an object. "
    "a bit/a little => a_bit; no intensity => default; much/a lot => much. "
    "Return an empty list when no optional preference is stated. JSON only; no tools.\n"
    "Instruction: {instruction}\nObject names: {names}\n"
)


def preference_schema(names: list[str]) -> dict:
    """Describe typed optional preferences without any hard-constraint fields."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["preferences"],
        "properties": {
            "preferences": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["kind", "sign", "magnitude"],
                    "properties": {
                        "kind": {
                            "type": "string",
                            "enum": ["speed", "direction", "distance"],
                        },
                        "sign": {"type": "integer", "enum": [-1, 1]},
                        "magnitude": {
                            "type": "string",
                            "enum": ["a_bit", "default", "much"],
                        },
                        "target": {
                            "type": "string",
                            "enum": sorted(set(names) | {"forward", "right", "up"}),
                        },
                    },
                },
            }
        },
    }


def validate_preferences(preferences: list[dict], names: list[str]) -> list[dict]:
    """Reject missing direction axes, unknown objects and leaked hard records."""
    Draft202012Validator(preference_schema(names)).validate(
        {"preferences": preferences}
    )
    for record in preferences:
        target = record.get("target")
        if record["kind"] == "direction" and target not in ("forward", "right", "up"):
            raise ValueError("A direction needs a positive robot-base axis as target")
        if record["kind"] == "distance" and target not in names:
            raise ValueError("A distance preference needs an exact scene object name")
        if record["kind"] == "speed" and target is not None and target not in names:
            raise ValueError(
                "A local speed preference needs an exact scene object name"
            )
    return copy.deepcopy(preferences)


def preference_prompt(instruction: str, names: list[str]) -> str:
    """Build a stateless request containing only the stated preference and names."""
    return PREFERENCE_TEMPLATE.format(
        instruction=json.dumps(instruction), names=json.dumps(names)
    )


def extract_preferences(
    instruction: str, names: list[str], *, client: JSONClient | None = None
) -> dict:
    """Use the interchangeable JSON client, including exact cached test replies."""
    request = preference_prompt(instruction, names)
    answer = (client or make_client()).complete_json(
        request, preference_schema(names), tag="soft_preferences"
    )
    preferences = validate_preferences(answer["preferences"], names)
    return {
        "preferences": preferences,
        "template_sha256": hashlib.sha256(PREFERENCE_TEMPLATE.encode()).hexdigest(),
    }


def hybrid_schema(graph: object, names: list[str]) -> dict:
    """Extend a copy; preserve every field of the original hard-task schema."""
    result = copy.deepcopy(task_schema(graph))
    result["properties"]["preferences"] = preference_schema(names)["properties"][
        "preferences"
    ]
    result["required"].append("preferences")
    return result


def hybrid_prompt(instruction: str, graph: object, names: list[str]) -> str:
    """Add soft-field instructions while preserving the frozen hard prompt text."""
    return (
        prompt(instruction, graph_summary(graph))
        + "\nAdditional optional field:\n"
        + preference_prompt(instruction, names)
    )


def extract_hybrid_instruction(
    instruction: str,
    graph: object,
    names: list[str],
    *,
    client: JSONClient | None = None,
) -> dict:
    """Compile the unchanged hard answer and retain independent soft preferences."""
    contract = hybrid_schema(graph, names)
    answer = (client or make_client()).complete_json(
        hybrid_prompt(instruction, graph, names), contract, tag="hybrid_extract"
    )
    Draft202012Validator(contract).validate(answer)
    hard = {key: value for key, value in answer.items() if key != "preferences"}
    return {
        "answer": hard,
        "compiled": with_graph(hard, graph),
        "preferences": validate_preferences(answer["preferences"], names),
        "template_sha256": hashlib.sha256(TEMPLATE.encode()).hexdigest(),
        "preference_template_sha256": hashlib.sha256(
            PREFERENCE_TEMPLATE.encode()
        ).hexdigest(),
        "parser": "hybrid_llm",
    }


def gelato_preferences(preferences: list[dict], names: list[str]) -> list[dict]:
    """Map soft records only to the unchanged original GELATO field language."""
    values = validate_preferences(preferences, names)
    weights = {"a_bit": 1, "default": 2, "much": 3}
    axes = {"forward": [1, 0, 0], "right": [0, 1, 0], "up": [0, 0, 1]}
    records = []
    for value in values:
        kind, sign, target = value["kind"], value["sign"], value.get("target")
        record = {
            "func": {
                "speed": "speed",
                "distance": "repel",
                "direction": "cartesian_grad",
            }[kind],
            "s": sign,
            "w": weights[value["magnitude"]],
            "obj_name": target,
            "dir": [0, 0, 0],
        }
        if kind == "direction":
            record.update(s=1, obj_name=None, dir=[sign * v for v in axes[target]])
        records.append(record)
    return records
