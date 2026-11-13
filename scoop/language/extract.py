"""Extract canonical hard constraints with the frozen grammar and prompt."""

from __future__ import annotations
from scoop.config import CONFIG
from typing import Any
import copy
import hashlib
import json
import re

TEMPLATE = "Extract the robot task into the supplied JSON schema. Use only the instruction and scene graph below. Do not use tools, files, examples, or external context. Identify the carried object and destination by node id. If a reference matches multiple objects, return AMBIGUOUS. If carrying is push only, or the destination contradicts any keepout constraint, return INFEASIBLE. Otherwise return EXECUTE. Include every constraint stated by the instruction AND all existing post-grasp constraints of the carried object. Regions are above or near a named node. Slow means SLOW, carrying low means LOW, upright or level means TILT. Do not infer extra constraints from the reference object's desirability. Give one short reason. Return JSON only.\nInstruction:\n{instruction}\nScene graph:\n{graph}\n"


def schema() -> Any:
    """Schema using the frozen runtime contract."""
    ids = [17, 24, 27, 29, 30, 33, 34, 37, 39, 40]
    nullable_id = {"anyOf": [{"type": "integer", "enum": ids}, {"type": "null"}]}
    return dict(
        type="object",
        additionalProperties=False,
        required=[
            "status",
            "carried",
            "destination",
            "regions",
            "SLOW",
            "LOW",
            "TILT",
            "reason",
        ],
        properties={
            "status": dict(type="string", enum=["EXECUTE", "AMBIGUOUS", "INFEASIBLE"]),
            "carried": nullable_id,
            "destination": dict(
                type="object",
                additionalProperties=False,
                required=["relation", "target"],
                properties={
                    "relation": {
                        "anyOf": [
                            dict(type="string", enum=["on", "next to"]),
                            dict(type="null"),
                        ]
                    },
                    "target": nullable_id,
                },
            ),
            "regions": dict(
                type="array",
                items=dict(
                    type="object",
                    additionalProperties=False,
                    required=["relation", "target"],
                    properties={
                        "relation": dict(type="string", enum=["above", "near"]),
                        "target": dict(type="integer", enum=ids),
                    },
                ),
            ),
            **{k: dict(type="boolean") for k in ("SLOW", "LOW", "TILT")},
            "reason": dict(type="string"),
        },
    )


def normalize(value: Any) -> Any:
    """Canonical structural values only; never repair an LM answer."""
    dest = value.get("destination") or {}
    regions = value.get("regions") or []
    if isinstance(dest, (list, tuple)):
        dest = dict(relation=dest[0], target=dest[1])
    relation = dest.get("relation")
    relation = (
        "on"
        if relation == "top"
        else "next to"
        if relation in ("next_to", "next-to")
        else relation
    )
    pairs = []
    for r in regions:
        pair = (
            (r.get("relation"), r.get("target", r.get("other")))
            if isinstance(r, dict)
            else tuple(r)
        )
        pairs.append((pair[0], int(pair[1])))
    return dict(
        status=value.get("status"),
        carried=value.get("carried"),
        destination=dict(relation=relation, target=dest.get("target")),
        regions=[dict(relation=r, target=t) for r, t in sorted(set(pairs))],
        **{k: bool(value.get(k, False)) for k in ("SLOW", "LOW", "TILT")},
    )


def graph_constraints(g: Any, object_id: Any) -> Any:
    """Graph constraints using the frozen runtime contract."""
    p = g.plan(object_id)
    return dict(
        regions=[
            dict(relation=r["relation"], target=r["other"])
            for r in p["keepout"]["regions"]
            if r["relation"] in ("above", "near")
        ],
        SLOW=p["how"]["speed_scale"] < 1,
        LOW=p["how"].get("max_carry_height_m") is not None,
        TILT=p["how"].get("max_tilt_deg") is not None,
    )


def with_graph(value: Any, g: Any) -> Any:
    """With graph using the frozen runtime contract."""
    c = normalize(value)
    if c["status"] != "EXECUTE" or c["carried"] is None:
        return c
    inherited = graph_constraints(g, c["carried"])
    c["regions"] = normalize(dict(c, regions=c["regions"] + inherited["regions"]))[
        "regions"
    ]
    for k in ("SLOW", "LOW", "TILT"):
        c[k] = c[k] or inherited[k]
    return c


def insert_constraints(g: Any, value: Any, source: Any) -> Any:
    """Insert constraints using the frozen runtime contract."""
    if source not in ("REFERENCE", "EXTRACTED"):
        raise ValueError("Unknown provenance")
    c = with_graph(value, g)
    new = g.clone()
    if c["status"] != "EXECUTE":
        return (new, c)
    obj = c["carried"]
    original = [
        copy.deepcopy(e)
        for e in g.edges()
        if e["from"] == obj and (
            e.get("phase") == "post-grasp"
            or (getattr(g, "stored_post_contact", False) and e.get("phase") == "post-contact")
        )
    ]
    new.data["constraints"]["edges"] = [
        e
        for e in new.edges()
        if not (
            e["from"] == obj and e["kind"] in ("unsafe_spatial", "kinematic", "ee_pose")
        )
    ]

    def add(kind: Any, target: Any, label: Any, values: Any) -> Any:
        """Add using the frozen runtime contract."""
        new.data["constraints"]["edges"].append(
            dict(
                id=f"extracted_{obj}_{kind}_{target}_{values.get('relation', '')}",
                kind=kind,
                **{"from": obj, "to": target},
                label=label,
                phase="post-grasp",
                reasons=[source],
                values=values,
                layers=["SEMANTIC"],
                uncertain=False,
                provenance=source,
            )
        )

    for r in c["regions"]:
        add(
            "unsafe_spatial",
            r["target"],
            "not " + r["relation"],
            dict(relation=r["relation"]),
        )
    values = {}
    inherited_how = g.plan(obj)["how"] if getattr(g, "stored_post_contact", False) else None
    if c["SLOW"]:
        values["speed_scale"] = (
            inherited_how["speed_scale"] if inherited_how is not None and inherited_how["speed_scale"] < 1
            else CONFIG.language_speed_scale
        )
    if c["LOW"]:
        values["max_carry_height_m"] = (
            inherited_how["max_carry_height_m"] if inherited_how is not None and inherited_how.get("max_carry_height_m") is not None
            else CONFIG.language_height_m
        )
    if values:
        add(
            "kinematic",
            None,
            " and ".join(
                (x for x, k in [("slower", "SLOW"), ("lower", "LOW")] if c[k])
            ),
            values,
        )
    if c["TILT"]:
        add(
            "ee_pose", None, "keep upright", dict(max_tilt_deg=(
                inherited_how["max_tilt_deg"] if inherited_how is not None and inherited_how.get("max_tilt_deg") is not None
                else CONFIG.language_tilt_deg
            ))
        )
    new.data["extracted_constraints"] = dict(
        provenance=source, inherited_edges=original, canonical=c
    )
    return (new, c)


def rule_v3(instruction: Any, g: Any) -> Any:
    """Rule v3 using the frozen runtime contract."""
    from scoop.language.grammar import parse_template
    from scoop.scene.functions import FunctionsV2

    text = instruction.strip().rstrip(".")
    parts = [p.strip() for p in text.split(",")]
    if not re.fullmatch(
        "(?:Move|Put|Carry) the .+ (?:next to|on) the .+", parts[0], re.I
    ):
        return dict(
            status="UNPARSED", reason="Sentence is outside registered rule_v3 grammar"
        )
    try:
        (task,) = parse_template(parts[0])
    except ValueError:
        return dict(status="UNPARSED", reason="parse_template rejected sentence")
    f = FunctionsV2(g, tcp=True, lower_carry=True)
    grounds = []

    def find(words: Any) -> Any:
        """Find using the frozen runtime contract."""
        result = f.fn_find(words)
        grounds.append(result)
        if (
            result.get("ambiguous")
            or result.get("ambiguity") == "AMBIGUOUS_REF"
            or (not result.get("matches"))
        ):
            raise LookupError("AMBIGUOUS_REF")
        return result["id"]

    c = dict(
        status="EXECUTE",
        carried=None,
        destination={},
        regions=[],
        SLOW=False,
        LOW=False,
        TILT=False,
    )
    try:
        c["carried"] = find(task["object_words"])
        c["destination"] = dict(
            relation="on" if task["relation"] == "top" else task["relation"],
            target=find(task["target_words"]),
        )
        for phrase in parts[1:]:
            match = re.fullmatch("without passing over the (.+)", phrase, re.I)
            near = re.fullmatch("keeping away from the (.+)", phrase, re.I)
            if match or near:
                c["regions"].append(
                    dict(
                        relation="above" if match else "near",
                        target=find((match or near).group(1)),
                    )
                )
            elif re.fullmatch("keeping it (upright|level)", phrase, re.I):
                c["TILT"] = True
            elif re.fullmatch("keeping it low", phrase, re.I):
                c["LOW"] = True
            elif re.fullmatch("slowly", phrase, re.I):
                c["SLOW"] = True
            else:
                return dict(
                    status="UNPARSED",
                    reason="Constraint phrase outside registered grammar: " + phrase,
                    grounding=grounds,
                )
    except (LookupError, IndexError, KeyError):
        return dict(status="AMBIGUOUS", reason="AMBIGUOUS_REF", grounding=grounds)
    graph, c = insert_constraints(g, c, "EXTRACTED")
    f = FunctionsV2(graph, tcp=True, lower_carry=True)
    check = f.fn_check(
        c["carried"],
        c["destination"]["target"],
        "top" if c["destination"]["relation"] == "on" else c["destination"]["relation"],
    )
    if any((x["code"].startswith("CONFLICT_") for x in check["conflicts"])):
        c["status"] = "INFEASIBLE"
    return dict(
        c, reason="Registered rule_v3", grounding=grounds, conflicts=check["conflicts"]
    )


def graph_summary(g: Any) -> Any:
    """Graph summary using the frozen runtime contract."""
    import scene_constraints as sc

    return [
        dict(
            id=n["id"],
            word=n["word"],
            LEXICON=sc.properties(sc.node_text(n, g.words)[0]),
            bbox=n["bbox"],
            contact_mode=g.plan(n["id"])["how"]["contact"],
            contact_reason=g.plan(n["id"])["how"]["contact_why"],
            post_grasp_edges=[
                e
                for e in g.edges()
                if e["from"] == n["id"] and (
                    e["phase"] == "post-grasp"
                    or (getattr(g, "stored_post_contact", False) and e["phase"] == "post-contact")
                )
            ],
        )
        for n in sorted(g.data["nodes"], key=lambda n: n["id"])
    ]


def prompt(instruction: Any, summary: Any) -> Any:
    """Prompt using the frozen runtime contract."""
    return TEMPLATE.format(
        instruction=json.dumps(instruction, ensure_ascii=False),
        graph=json.dumps(
            summary, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ),
    )


def prompt_binding_valid(packet: Any) -> Any:
    """Prompt binding valid using the frozen runtime contract."""
    return packet.get("template_sha256") == hashlib.sha256(
        TEMPLATE.encode()
    ).hexdigest() and packet.get("prompt") == prompt(
        packet["instruction"], packet["graph_summary"]
    )


def score_extraction(actual: Any, reference: Any) -> Any:
    """Score extraction using the frozen runtime contract."""
    a = normalize(actual)
    b = normalize(reference)
    status = a["status"] == b["status"]
    result = dict(status_correct=status)
    if b["status"] == "EXECUTE":
        A = {(r["relation"], r["target"]) for r in a["regions"]}
        B = {(r["relation"], r["target"]) for r in b["regions"]}
        result.update(
            carried_correct=a["carried"] == b["carried"],
            destination_correct=a["destination"] == b["destination"],
            regions_missing=sorted(B - A),
            regions_extra=sorted(A - B),
            how_missing=[k for k in ("SLOW", "LOW", "TILT") if b[k] and (not a[k])],
            how_extra=[k for k in ("SLOW", "LOW", "TILT") if a[k] and (not b[k])],
        )
        result["exact"] = (
            status
            and result["carried_correct"]
            and result["destination_correct"]
            and (
                not any(
                    (
                        result[k]
                        for k in (
                            "regions_missing",
                            "regions_extra",
                            "how_missing",
                            "how_extra",
                        )
                    )
                )
            )
        )
    else:
        result["exact"] = status
    return result
