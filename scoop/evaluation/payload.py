"""Replay saved full states at 100 Hz to measure payload/environment contacts."""

from __future__ import annotations
from scoop.core.config import CONFIG
from typing import Any
from pathlib import Path
import numpy as np
import mujoco
from scoop.core.io import read, write, sha, now


def context(spec: Any) -> Any:
    """Context using the frozen runtime contract."""
    model = mujoco.MjModel.from_xml_path(str(Path(spec["scene"]) / "scene.xml"))
    data = mujoco.MjData(model)
    body = model.body(f"k_obj_{spec['object_id']}_cleaned").id
    payload = set((i for i in range(model.ngeom) if int(model.geom_bodyid[i]) == body))
    if not payload:
        raise ValueError("Payload geoms absent")
    return (model, data, body, payload)


def contacts(model: Any, data: Any, payload: Any, exempt: Any = None) -> Any:
    """Contacts using the frozen runtime contract."""
    rows = []
    exempted = []
    for c in data.contact:
        a, b = (int(c.geom1), int(c.geom2))
        if (a in payload) == (b in payload):
            continue
        other = b if a in payload else a
        if int(model.geom_group[other]) == 5:
            continue
        name = model.body(int(model.geom_bodyid[other])).name
        row = dict(
            geom1=model.geom(a).name,
            geom2=model.geom(b).name,
            body1=model.body(int(model.geom_bodyid[a])).name,
            body2=model.body(int(model.geom_bodyid[b])).name,
            distance_m=float(c.dist),
            penetration_m=max(0.0, -float(c.dist)),
        )
        if exempt is not None and name == f"k_obj_{exempt}_cleaned":
            exempted.append(row)
        else:
            rows.append(row)
    return (rows, exempted)


def replay(folder: Any, out: Any) -> Any:
    """Replay using the frozen runtime contract."""
    folder = Path(folder)
    spec = read(folder / "spec.json")
    states = folder / "native/full_states.npz"
    rf = (
        folder / "execution_result.json"
        if (folder / "execution_result.json").exists()
        else folder / "result.json"
    )
    if not states.exists():
        r = dict(
            status="UNMEASURED",
            payload_clean=None,
            reason="full_states.npz absent",
            folder=str(folder),
            result_sha256=sha(rf) if rf.exists() else None,
        )
        write(out, r)
        return r
    binding = dict(
        scene_xml_sha256=sha(Path(spec["scene"]) / "scene.xml"),
        states_sha256=sha(states),
        spec_sha256=sha(folder / "spec.json"),
        result_sha256=sha(rf),
        source_sha256=sha(__file__),
        sample_hz=CONFIG.clearance_hz,
        exempt_destination=spec.get("exempt_destination"),
    )
    if Path(out).exists():
        r = read(out)
        if r.get("binding") != binding:
            raise ValueError(
                "Existing payload evidence binding mismatch; do not overwrite"
            )
        return r
    model, data, body, payload = context(spec)
    with np.load(states) as z:
        q = z["qpos"].copy()
        times = z["time_s"].copy()
    if (
        len(q) != len(times)
        or len(q) == 0
        or q.shape[1] != model.nq
        or (not np.isfinite(q).all())
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Invalid full-state witness")
    period = max(1, round(1 / (CONFIG.clearance_hz * model.opt.timestep)))
    samples = 0
    bad = 0
    minimum = 0.0
    worst = None
    pairs = {}
    exempt_samples = 0
    for i in range(0, len(q), period):
        data.qpos[:] = q[i]
        mujoco.mj_forward(model, data)
        cs, ex = contacts(model, data, payload, spec.get("exempt_destination"))
        samples += 1
        exempt_samples += len(ex)
        bad += int(any((c["distance_m"] < 0 for c in cs)))
        for c in cs:
            if c["distance_m"] >= 0:
                continue
            row = dict(c, time_s=float(times[i]), frame_index=i)
            if c["distance_m"] < minimum:
                minimum = c["distance_m"]
                worst = row
            key = " | ".join(sorted((c["body1"], c["body2"])))
            p = pairs.setdefault(
                key,
                dict(
                    contact_samples=0,
                    max_penetration_m=0.0,
                    first_time_s=float(times[i]),
                    worst=None,
                ),
            )
            p["contact_samples"] += 1
            if c["penetration_m"] > p["max_penetration_m"]:
                p.update(max_penetration_m=c["penetration_m"], worst=row)
    r = dict(
        utc=now(),
        status="MEASURED",
        folder=str(folder),
        object_id=spec["object_id"],
        task_id=spec.get("task_id"),
        method=spec.get("method"),
        payload_clean=bad == 0,
        samples=samples,
        penetrating_sample_frames=bad,
        max_penetration_m=-minimum,
        worst=worst,
        pairs=pairs,
        exempted_contact_samples=exempt_samples,
        binding=binding,
        sampling=dict(
            requested_hz=CONFIG.clearance_hz,
            period_steps=period,
            native_timestep_s=float(model.opt.timestep),
            actual_hz=1 / (period * model.opt.timestep),
            first_time_s=float(times[0]),
            last_time_s=float(times[-1]),
        ),
        scope="Saved actual qpos mj_forward only; no dynamics re-execution, no geometric correction; strict dist<0; robot group5 excluded; declared destination only exempt",
    )
    write(out, r)
    return r
