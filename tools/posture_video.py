"""Render timing-aligned MuJoCo comparisons of saved planning references."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import re
import sys

import mujoco
import numpy as np

from scoop.checking.state import StateChecker
from scoop.core.io import sha, write
from tools.posture_metrics import SavedPlan, bound_plan, load_plan, read_rows


DEVELOPMENT_CASES = ("v10a_05", "v10a_02", "v10a_17", "v10b_00", "v9b_22")
DEVELOPMENT_CONFIGS = ("RRT", "RA", "RD", "RB", "RBD", "RK", "RC")
RANKING_RULE = (
    "Rank complete RRT/selected PLANNED pairs in descending order of "
    "max(abs(elbow excess difference) / 0.02 m, abs(max joint excursion "
    "difference) / 0.5 rad). Break ties by ascending task_id."
)
IDENTITY = ("task_id", "set", "seed", "spec_sha256", "scene_xml_sha256", "state_sha256")
CAMERA_AZIMUTH = 135.0
CAMERA_ELEVATION = -24.0
TITLE_HEIGHT = 36


def _index(rows: list[dict], configs: tuple[str, ...]) -> dict[tuple[str, str], dict]:
    index = {}
    for row in rows:
        if row["config_id"] not in configs:
            continue
        key = (row["task_id"], row["config_id"])
        if key in index:
            raise ValueError(f"More than one primary result for {key}. Select canonical attempts.")
        index[key] = row
    return index


def development_jobs(rows: list[dict]) -> list[dict]:
    """Take the five fixed cases and every R configuration, including failures."""
    index = _index(rows, DEVELOPMENT_CONFIGS)
    task_ids = {task for task, _ in index}
    jobs = []
    for name in DEVELOPMENT_CASES:
        matches = sorted(task for task in task_ids if re.search(f"(?:^|_){name}(?:_|$)", task))
        if len(matches) != 1:
            raise ValueError(f"Expected one result task matching {name}, found {matches}")
        task = matches[0]
        missing = [config for config in DEVELOPMENT_CONFIGS if (task, config) not in index]
        if missing:
            raise ValueError(f"Missing development video results for {task}: {missing}")
        jobs.append({"task_id": task, "rows": [index[task, config] for config in DEVELOPMENT_CONFIGS]})
    return jobs


def holdout_jobs(rows: list[dict], selected: str, baseline: str = "RRT") -> list[dict]:
    """Select the five largest posture contrasts on the holdout."""
    if selected == baseline:
        raise ValueError("The reference and selected configuration must have distinct labels")
    index = _index(rows, (baseline, selected))
    jobs = []
    for task in sorted({task for task, _ in index}):
        if (task, baseline) not in index or (task, selected) not in index:
            raise ValueError(f"Missing comparison result for {task}")
        pair = [index[task, baseline], index[task, selected]]
        if any(row["status"] != "PLANNED" for row in pair):
            continue
        elbow = abs(pair[0]["link4_z_excess_m"] - pair[1]["link4_z_excess_m"])
        joints = abs(pair[0]["max_joint_excursion_rad"] - pair[1]["max_joint_excursion_rad"])
        if not math.isfinite(elbow) or not math.isfinite(joints):
            raise ValueError(f"Nonfinite posture difference for {task}")
        jobs.append({
            "task_id": task, "rows": pair,
            "elbow_excess_difference_m": elbow, "max_joint_excursion_difference_rad": joints,
            "normalized_posture_difference": max(elbow / 0.02, joints / 0.5),
        })
    if len(jobs) < 5:
        raise ValueError(f"Expected at least five fully planned holdout pairs, found {len(jobs)}")
    return sorted(jobs, key=lambda job: (-job["normalized_posture_difference"], job["task_id"]))[:5]


def interpolate(plan: SavedPlan, time_s: float) -> np.ndarray:
    """Interpolate joints by saved timestamps and hold the endpoint afterward."""
    upper = int(np.searchsorted(plan.time_s, time_s, side="right"))
    if upper == len(plan.q):
        return plan.q[-1]
    if upper == 0:
        return plan.q[0]
    lower = upper - 1
    alpha = (time_s - plan.time_s[lower]) / (plan.time_s[upper] - plan.time_s[lower])
    return plan.q[lower] + alpha * (plan.q[upper] - plan.q[lower])


def _camera(checker: StateChecker, plans: list[SavedPlan]) -> mujoco.MjvCamera:
    checker.set(plans[0].q[0])
    base = checker.data.xpos[checker.model.body("link0").id]
    points = np.vstack([base, *(plan.hand for plan in plans)])
    lower, upper = points.min(axis=0), points.max(axis=0)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (lower + upper) / 2
    camera.distance = max(1.65, 2.1 * float(np.linalg.norm(upper - lower)))
    camera.azimuth = CAMERA_AZIMUTH
    camera.elevation = CAMERA_ELEVATION
    return camera


def _camera_record(renderer: mujoco.Renderer) -> list[dict]:
    return [
        {
            "position_m": camera.pos.tolist(),
            "forward": camera.forward.tolist(),
            "up": camera.up.tolist(),
            "near_m": float(camera.frustum_near),
            "far_m": float(camera.frustum_far),
            "frustum_bottom": float(camera.frustum_bottom),
            "frustum_top": float(camera.frustum_top),
            "frustum_horizontal_center": float(camera.frustum_center),
            "orthographic": bool(camera.orthographic),
        }
        for camera in renderer.scene.camera
    ]


def _visible_robot(renderer: mujoco.Renderer, model: mujoco.MjModel) -> dict[str, int]:
    """Count three robot link silhouettes decoded from actual render segmentation."""
    renderer.enable_segmentation_rendering()
    try:
        image = renderer.render()
    finally:
        renderer.disable_segmentation_rendering()
    geoms = image[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM
    ids = image[:, :, 0][geoms]
    ids = ids[(ids >= 0) & (ids < model.ngeom)]
    bodies = model.geom_bodyid[ids]
    names = ("link2", "link4", "hand")
    return {name: int(np.count_nonzero(bodies == model.body(name).id)) for name in names}


def _verify_video(path: Path, frames: int, size: tuple[int, int], fps: int) -> dict:
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot decode comparison video: {path}")
        decoded_fps = capture.get(cv2.CAP_PROP_FPS)
        if abs(decoded_fps - fps) > 0.01:
            raise RuntimeError(f"Unexpected decoded video speed {decoded_fps}: {path}")
        count = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if (frame.shape[1], frame.shape[0]) != size or np.ptp(frame) == 0:
                raise RuntimeError(f"Blank or mis-sized decoded frame {count}: {path}")
            count += 1
        if count != frames:
            raise RuntimeError(f"Decoded {count} frames, expected {frames}: {path}")
        return {"decoded_frames": count, "fps": decoded_fps, "duration_s": count / decoded_fps}
    finally:
        capture.release()


def render_video(
    spec: dict, panels: list[tuple[dict, SavedPlan | None]], target: Path,
    *, fps: int = 20, tile_size: tuple[int, int] = (480, 360),
) -> dict:
    """Render one case with one GL context and one in-process MP4 encoder."""
    import cv2
    from OpenGL.GL import GL_RENDERER, GL_VERSION, glGetString

    width, height = tile_size
    if fps < 1 or width < 300 or height < 200 or width % 2 or height % 2:
        raise ValueError("Use positive fps and even tile dimensions of at least 300 by 200")
    if target.is_file() or target.with_suffix(".json").is_file():
        raise FileExistsError(f"Video or evidence already exists: {target}")
    staged = target.with_name(target.stem + ".encoding.mp4")
    if staged.exists():
        raise FileExistsError(f"Unfinished video preserved: {staged}")

    plans = [plan for _, plan in panels if plan is not None]
    if not plans:
        raise ValueError("Comparison video requires at least one saved trajectory")
    n_frames = math.ceil(max(plan.duration_s for plan in plans) * fps) + fps + 1
    cols = min(3, len(panels))
    rows = math.ceil(len(panels) / cols)
    tile_height = height + TITLE_HEIGHT
    size = (cols * width, rows * tile_height)
    target.parent.mkdir(parents=True, exist_ok=True)
    checker = StateChecker(spec)
    model = checker.model
    camera = _camera(checker, plans)
    options = mujoco.MjvOption()
    options.geomgroup[5] = 1
    # Panda collision meshes share the visual group in the frozen scene. Drop
    # collision copies from the render scene only, leaving the model unchanged.
    robot_collision = (model.geom_group == 5) & ((model.geom_contype | model.geom_conaffinity) != 0)
    captures = {
        row["config_id"]: {0, round(plan.duration_s * fps / 2), math.ceil(plan.duration_s * fps)}
        for row, plan in panels if plan is not None
    }
    sampled_views = []
    evidence = {}
    backend = {}

    with mujoco.Renderer(model, height=height, width=width) as renderer:
        backend = {
            "mujoco_version": mujoco.mj_versionString(),
            "gl_renderer": glGetString(GL_RENDERER).decode("utf-8", "replace"),
            "gl_version": glGetString(GL_VERSION).decode("utf-8", "replace"),
        }
        writer = cv2.VideoWriter(str(staged), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        try:
            if not writer.isOpened():
                raise RuntimeError(f"Cannot open in-process MP4 encoder: {staged}")
            backend["video_writer"] = writer.getBackendName()
            for index in range(n_frames):
                clock = index / fps
                frame = np.full((size[1], size[0], 3), (28, 25, 24), dtype=np.uint8)
                for i, (row, plan) in enumerate(panels):
                    x, y = i % cols * width, i // cols * tile_height
                    config = row["config_id"]
                    if plan is None:
                        caption = f"{config}  |  {row['status']}"
                    else:
                        elapsed = min(clock, plan.duration_s)
                        checker.set(interpolate(plan, elapsed))
                        renderer.update_scene(checker.data, camera=camera, scene_option=options)
                        for j in range(renderer.scene.ngeom):
                            geom = renderer.scene.geoms[j]
                            if (geom.objtype == mujoco.mjtObj.mjOBJ_GEOM
                                    and 0 <= geom.objid < model.ngeom and robot_collision[geom.objid]):
                                geom.rgba[3] = 0.0
                        image = renderer.render()
                        if np.ptp(image) < 10:
                            raise RuntimeError(f"Near-empty render for {config}, frame {index}")
                        frame[y + TITLE_HEIGHT:y + tile_height, x:x + width] = image[:, :, ::-1]
                        caption = f"{config}  |  planned {elapsed:.2f} / {plan.duration_s:.2f} s"
                        if index in captures[config]:
                            if not sampled_views:
                                sampled_views = _camera_record(renderer)
                            visible = _visible_robot(renderer, model)
                            evidence.setdefault(config, []).append({
                                "frame": index, "time_s": elapsed, "visible_pixels": visible,
                            })
                    cv2.putText(frame, caption, (x + 9, y + 24), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (240, 240, 240), 1, cv2.LINE_AA)
                writer.write(frame)
        finally:
            writer.release()

    for config, samples in evidence.items():
        if any(sum(sample["visible_pixels"].values()) < 10 for sample in samples):
            raise RuntimeError(f"Robot absent in sample render for {config}: {samples}")
    decoded = _verify_video(staged, n_frames, size, fps)
    record = dict(
        decoded, video=str(target.resolve()), sha256=sha(staged),
        width=size[0], height=size[1], display="planned kinematic replay at original timestamps",
        context=backend, actual_camera=sampled_views, sampled_robot_visibility=evidence,
    )
    os.rename(staged, target)
    return record


def render_job(job: dict, output: Path, *, fps: int, tile_size: tuple[int, int]) -> dict:
    """Bind all panels to the same source task and write verified video evidence."""
    task = job["task_id"]
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", task):
        raise ValueError(f"Unsafe video task id: {task}")
    reference = job["rows"][0]
    spec = None
    panels = []
    for row in job["rows"]:
        if any(row[key] != reference[key] for key in IDENTITY) or row["task_id"] != task:
            raise ValueError(f"Panels have different task provenance: {task}")
        plan = None
        if row["status"] == "PLANNED":
            panel_spec, path = bound_plan(row)
            if spec is None:
                spec = panel_spec
            elif spec != panel_spec:
                raise ValueError(f"Resolved panel specifications differ: {task}")
            plan = load_plan(path)
            if not math.isclose(plan.duration_s, row["duration_s"], rel_tol=0, abs_tol=1e-9):
                raise ValueError(f"Saved duration differs from result row: {path}")
        panels.append((row, plan))
    if spec is None:
        raise ValueError(f"No planned panel for {task}")

    target = output / f"{task}.mp4"
    record = render_video(spec, panels, target, fps=fps, tile_size=tile_size)
    record.update({
        "task_id": task,
        "task_identity": {key: reference[key] for key in IDENTITY},
        "panels": [
            {key: row.get(key) for key in ("config_id", "status", "reason", "output", "planned_sha256",
                                           "duration_s", "SAFE_DONE_plus_payload")}
            for row, _ in panels
        ],
        "selection": {key: value for key, value in job.items() if key not in ("task_id", "rows")},
    })
    write(target.with_suffix(".json"), record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", choices=("development", "holdout"), required=True)
    parser.add_argument("--selected", help="Selected R holdout configuration")
    parser.add_argument("--baseline", default="RRT")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--list-only", action="store_true")
    parser.add_argument("--task", help="Only render one task from the predetermined selection")
    args = parser.parse_args()
    rows = read_rows(args.rows)
    if args.cohort == "holdout":
        if args.selected is None:
            parser.error("--selected is required for a holdout comparison")
        jobs = holdout_jobs(rows, args.selected, args.baseline)
    else:
        jobs = development_jobs(rows)
    selected = [job for job in jobs if args.task is None or job["task_id"] == args.task]
    if not selected:
        parser.error("The requested task is outside the video selection")
    write(args.output / f"{args.cohort}_video_selection.json", {
        "source_rows": str(args.rows.resolve()),
        "source_rows_sha256": sha(args.rows),
        "rank_rule": RANKING_RULE if args.cohort == "holdout" else None,
        "jobs": jobs,
    })
    if args.list_only:
        return
    for job in selected:
        try:
            result = render_job(job, args.output, fps=args.fps, tile_size=(args.width, args.height))
        except (OSError, RuntimeError, ValueError) as error:
            print(f"Video failed for {job['task_id']}: {error}", file=sys.stderr)
            raise
        print(f"Verified {result['decoded_frames']} frames: {result['video']}", flush=True)


if __name__ == "__main__":
    main()