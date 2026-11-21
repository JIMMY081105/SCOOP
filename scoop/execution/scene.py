"""Convert graph primitives and locate the Panda joint state."""

from __future__ import annotations
from typing import Any
import numpy as np
from scipy.spatial.transform import Rotation


def primitive_record(n: Any, words: Any) -> Any:
    """Primitive record using the frozen runtime contract."""
    p = n["primitive"]
    kind = p["type"].lower()
    extent = np.asarray(p["size"], float) * (1 if kind == "sphere" else 2)
    if kind == "plane":
        extent[2] = 0.01
    word = words[str(n["id"])]["word"]
    name = word.replace(" ", "_") + "_" + str(n["id"])
    return dict(
        obj_name=name,
        source_id=n["id"],
        object_type=kind,
        center=p["position"],
        rotation_matrix=Rotation.from_quat(p["orientation"], scalar_first=True)
        .as_matrix()
        .tolist(),
        extent=extent.tolist(),
        body_name=f"k_obj_{n['id']}_cleaned",
        geom_name=f"k_obj_{n['id']}_cleaned_g",
        uncertain=words[str(n["id"])].get("uncertain", False),
        source_primitive=p,
    )


def robot_indices(model: Any) -> Any:
    """Robot indices using the frozen runtime contract."""
    return np.array([model.joint(f"joint{i}").qposadr[0] for i in range(1, 8)])
