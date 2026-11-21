"""Run a complete local instruction, planning, execution and scoring pipeline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from scoop.core.io import read, sha, write
from scoop.language.client import CachedClient, request_key
from scoop.language.factory import make_client
from scoop.core.paths import GRAPH


def _cached_client(path: Path | None):
    if path is None:
        return make_client()
    record = read(path)
    packet = record["prompt_packet"]
    return CachedClient(
        {request_key(packet["prompt"], packet["schema"]): record["cached_answer"]}
    )


def _preference_client(path: Path | None, text: str, names: list[str]):
    """Replay a declared soft answer through the same interchangeable JSON client."""
    if path is None:
        return make_client()
    from scoop.experimental.hybrid.language import preference_prompt, preference_schema

    answer = read(path)
    return CachedClient(
        {request_key(preference_prompt(text, names), preference_schema(names)): answer}
    )


def run(args: argparse.Namespace) -> dict:
    """Execute one method using a shared initialized task and unchanged hard gates."""
    from scoop.evaluation.execution import measure
    from scoop.evaluation.payload import replay as payload_replay
    from scoop.language.service import extract_instruction
    from scoop.tasks.scene.graph import load
    from scoop.execution.joint import execute
    from scoop.tasks.spec import load_spec

    output = Path(
        args.output
        or Path("runs") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    ).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose an empty run output directory")
    output.mkdir(parents=True, exist_ok=True)
    graph = load(args.scene, exported_path=getattr(args, "exports", None))
    preference_text = getattr(args, "preference", None)
    if preference_text is not None and args.method not in (
        "hybrid",
        "gelato-rule",
        "gelato-native",
    ):
        raise ValueError("Soft preferences require hybrid or a GELATO method")
    if args.method == "hybrid" and preference_text is None and args.parser == "llm":
        from scoop.experimental.hybrid.language import extract_hybrid_instruction
        from scoop.execution.scene import primitive_record

        names = [
            primitive_record(node, graph.words)["obj_name"]
            for node in graph.data["nodes"]
        ]
        packet = extract_hybrid_instruction(
            args.instruction, graph, names, client=_cached_client(args.cache)
        )
    else:
        packet = extract_instruction(
            args.instruction,
            graph,
            parser=args.parser,
            client=_cached_client(args.cache),
        )
    write(output / "extraction.json", packet)
    canonical = packet["compiled"]
    if canonical["status"] != "EXECUTE":
        result = dict(
            status=canonical["status"],
            SAFE_DONE=False,
            native_executed=False,
            reason=packet["answer"].get("reason"),
            output=str(output),
        )
        write(output / "result.json", result)
        return result
    if args.task is not None:
        spec = load_spec(args.task)
        if spec["object_id"] != canonical["carried"]:
            raise ValueError(
                "The initialized task carries a different extracted object"
            )
        if "canonical" in spec and spec["canonical"] != canonical:
            raise ValueError(
                "The initialized task does not match the extracted hard constraints"
            )
    else:
        from scoop.execution.build import build_scene
        from scoop.tasks.build import build_task

        if getattr(graph, "stored_post_contact", False) and args.sim_scene is None:
            from scoop.tasks.scene.mesh_import import build_mesh_scene

            if args.mesh_scene is None:
                raise ValueError("A stored post-contact graph needs its own exported mesh scene")
            scene = build_mesh_scene(output / "scene", args.mesh_scene)
        else:
            scene = (
                Path(args.sim_scene)
                if args.sim_scene is not None
                else build_scene(output / "scene", exported_assets=args.mesh_scene)
            )
        identity = hashlib.sha256(
            (
                sha(scene / "scene.xml")
                + sha(scene / "settled_state.npz")
                + json.dumps(canonical, sort_keys=True)
            ).encode()
        ).hexdigest()[:16]
        construction, spec = build_task(identity, canonical, graph, scene)
        write(output / "construction.json", construction)
        if spec is None or construction["status"] != "FEASIBLE":
            result = dict(
                status="TASK_INFEASIBLE",
                SAFE_DONE=False,
                native_executed=False,
                construction=construction,
                output=str(output),
            )
            write(output / "result.json", result)
            return result
    spec.update(method=args.method, executor="joint")
    if spec.get("baseline_speed") is None:
        from scoop.experimental.baselines.pipeline import reshape_path, track_path

        baseline = output / "matched_baseline"
        baseline.mkdir()
        matched = dict(spec, method="geopf")
        write(baseline / "spec.json", matched)
        reshape_path(matched, baseline, [])
        track_path(matched, baseline)
        execute(
            Path(matched["scene"]),
            baseline / "whole_reference.npz",
            Path(matched["state"]),
            baseline / "native",
            q_reference=baseline / "whole_reference.npz",
            object_id=matched["object_id"],
            mode=matched["mode"],
        )
        spec["baseline_speed"] = measure(matched, baseline)["average_speed_m_s"]
    write(output / "spec.json", spec)
    preferences = packet.get("preferences", [])
    if preference_text is not None or (
        args.method == "hybrid" and args.parser == "rule"
    ):
        from scoop.experimental.hybrid.language import extract_preferences

        names = [record["obj_name"] for record in spec["world"]]
        text = preference_text if preference_text is not None else args.instruction
        soft = extract_preferences(
            text,
            names,
            client=_preference_client(
                getattr(args, "preference_cache", None), text, names
            ),
        )
        preferences = soft["preferences"]
        write(output / "preferences.json", soft)
    if args.method == "scoop":
        from scoop.planners.rrt_connect import plan

        plan(output, args.seed)
        planning = read(output / "joint_plan.json")
        if planning["status"] != "PLANNED":
            result = dict(
                status=planning["status"],
                SAFE_DONE=False,
                native_executed=False,
                planning=planning,
                output=str(output),
            )
            write(output / "result.json", result)
            return result
    elif args.method in ("geopf", "gelato-rule", "gelato-native"):
        from scoop.experimental.baselines import gelato_original as gelato
        from scoop.experimental.baselines.pipeline import reshape_path, track_path

        constraints = [] if args.method == "geopf" else spec["constraints"]
        if args.method == "gelato-native":
            names = [record["obj_name"] for record in spec["world"]]
            if args.gelato_cache is not None:
                cached = read(args.gelato_cache)
                client = CachedClient(
                    {
                        request_key(
                            gelato.parser_prompt(args.instruction, names),
                            gelato.constraint_schema(names),
                        ): cached
                    }
                )
            else:
                client = make_client()
            constraints = gelato.parse_instruction(
                args.instruction, names, client=client
            )["constraints"]
        if preferences:
            from scoop.experimental.hybrid.language import gelato_preferences

            constraints = list(constraints) + gelato_preferences(
                preferences, [record["obj_name"] for record in spec["world"]]
            )
        reshape_path(spec, output, constraints)
        track_path(spec, output)
    elif args.method == "hybrid":
        from scoop.experimental.hybrid.pipeline import adapt
        from scoop.planners.rrt_connect import plan

        base = output / "safe_base"
        base.mkdir()
        write(base / "spec.json", dict(spec, method="scoop"))
        plan(base, args.seed)
        planning = read(base / "joint_plan.json")
        if planning["status"] == "PLANNED":
            planning = adapt(spec, base / "whole_reference.npz", output, preferences)
        if planning["status"] != "PLANNED":
            result = dict(
                status=planning["status"],
                SAFE_DONE=False,
                native_executed=False,
                planning=planning,
                output=str(output),
            )
            write(output / "result.json", result)
            return result
    else:
        raise ValueError("Unknown planning method")
    execute(
        Path(spec["scene"]),
        output / "whole_reference.npz",
        Path(spec["state"]),
        output / "native",
        q_reference=output / "whole_reference.npz",
        object_id=spec["object_id"],
        mode=spec["mode"],
    )
    result = measure(spec, output)
    write(output / "execution_result.json", result)
    payload = payload_replay(output, output / "payload.json")
    result.update(
        payload_clean=payload["payload_clean"],
        SAFE_DONE_plus_payload=result["SAFE_DONE"] and payload["payload_clean"],
        native_executed=True,
        output=str(output),
        instruction=args.instruction,
    )
    if args.method == "hybrid":
        result.update(
            experimental=True,
            preferences=preferences,
            hybrid=read(output / "hybrid.json"),
        )
    write(output / "result.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    """Expose the common five-method command and portable scene inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser(
        "run", help="Extract, plan, execute and score one instruction"
    )
    command.add_argument(
        "--scene",
        type=Path,
        default=GRAPH,
        help="Local directory containing scene_graph.json and words.json",
    )
    command.add_argument("--instruction", required=True)
    command.add_argument(
        "--method",
        choices=["scoop", "gelato-rule", "gelato-native", "geopf", "hybrid"],
        default="scoop",
    )
    command.add_argument("--parser", choices=["llm", "rule"], default="llm")
    command.add_argument(
        "--cache", type=Path, help="An exact hard-extraction request and cached answer"
    )
    command.add_argument(
        "--gelato-cache", type=Path, help="Cached native GELATO constraints"
    )
    command.add_argument(
        "--preference", help="Optional soft motion request, such as a bit faster"
    )
    command.add_argument(
        "--preference-cache",
        type=Path,
        help="A cached JSON object containing preferences",
    )
    command.add_argument(
        "--task",
        type=Path,
        help="An initialized portable TaskSpec; skips reconstruction of its start state",
    )
    command.add_argument(
        "--sim-scene", type=Path, help="An existing Panda scene with settled_state.npz"
    )
    command.add_argument(
        "--mesh-scene",
        type=Path,
        help="Exported object mesh scene to combine with the Panda",
    )
    command.add_argument(
        "--exports",
        type=Path,
        help="Explicit object-registration metadata; defaults to the graph directory",
    )
    command.add_argument("--output", type=Path)
    command.add_argument("--seed", type=int, default=20261110)
    args = parser.parse_args(argv)
    result = run(args)
    print(
        json.dumps(
            {
                key: result.get(key)
                for key in [
                    "status",
                    "method",
                    "SAFE_DONE",
                    "SAFE_DONE_plus_payload",
                    "output",
                ]
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
