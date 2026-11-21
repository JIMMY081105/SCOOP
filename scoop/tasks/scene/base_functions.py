"""Map graph constraints to placement geometry and original GELATO records."""

from __future__ import annotations
from scoop.core.config import CONFIG
from typing import Any
import numpy as np
from scoop.execution.scene import primitive_record


class Functions:
    def __init__(
        self, graph: Any, *, weight: Any = CONFIG.gelato_rule_weight, **kwargs: Any
    ) -> Any:
        """Init using the frozen runtime contract."""
        self.g = graph
        self.weight = weight
        self.calls = []
        self.i0 = False

    def fn_before(self, object_id: Any) -> Any:
        """Fn before using the frozen runtime contract."""
        return self.g.plan(object_id)["before"]

    def fn_how(self, object_id: Any) -> Any:
        """Fn how using the frozen runtime contract."""
        return self.g.plan(object_id)["how"]

    def fn_keepout(self, object_id: Any) -> Any:
        """Fn keepout using the frozen runtime contract."""
        return self.g.plan(object_id)["keepout"]

    def fn_plan(self, object_id: Any) -> Any:
        """Fn plan using the frozen runtime contract."""
        return self.g.plan(object_id)

    def fn_edges(self, kind: Any = None) -> Any:
        """Fn edges using the frozen runtime contract."""
        return self.g.edges(kind)

    def fn_subgraph(self, object_id: Any, hops: Any = 1) -> Any:
        """Fn subgraph using the frozen runtime contract."""
        return dict(
            text=self.g.query.subgraph(self.g.data, self.g.node(object_id), hops)
        )

    def fn_check(
        self,
        object_id: Any,
        target_id: Any = None,
        relation: Any = "top",
        action: Any = "carry",
    ) -> Any:
        """Fn check using the frozen runtime contract."""
        how = self.fn_how(object_id)
        regions = self.fn_keepout(object_id)["regions"]
        conflicts = []
        if action in ("carry", "grasp_carry") and how["contact"] == "push only":
            conflicts.append(
                dict(
                    code="CONFLICT_CONTACT_MODE",
                    why=how["contact_why"],
                    runtime_note="grasp_carry includes vertical lift even for next_to; compliant MODE never lifts push-only objects",
                )
            )
        if target_id is not None and any((r["other"] == target_id for r in regions)):
            conflicts.append(
                dict(
                    code="CONFLICT_DESTINATION_KEEPOUT",
                    why="destination is a keepout object",
                )
            )
        return dict(
            object_id=object_id,
            target_id=target_id,
            relation=relation,
            action=action,
            allowed=not conflicts,
            conflicts=conflicts,
            stated="generate and mark violations",
            compliant="blocked"
            if any((c["code"] == "CONFLICT_CONTACT_MODE" for c in conflicts))
            else "no keepout exemptions",
        )

    def fn_place(self, object_id: Any, target_id: Any, relation: Any = "top") -> Any:
        """Fn place using the frozen runtime contract."""
        obj = self.g.node(object_id)
        dest = self.g.node(target_id)
        r = primitive_record(obj, self.g.words)
        d = primitive_record(dest, self.g.words)
        from scoop.tasks.scene.geometry import Primitive

        o = Primitive.from_record(r)
        t = Primitive.from_record(d)
        top = float(t.vertices().max(0)[2])
        height = float(np.ptp(o.vertices()[:, 2]))
        grasp = np.asarray(o.center).copy()
        grasp[2] = max(
            o.center[2], float(o.vertices().max(0)[2]) - CONFIG.grasp_from_top_m
        )
        end = np.asarray(t.center).copy()
        end[2] = top + height / 2 + CONFIG.placement_gap_m
        ambiguity = []
        if relation in ("next to", "next_to"):
            direction = -np.asarray(t.center)[:2]
            direction /= max(np.linalg.norm(direction), 1e-09)
            end[:2] += direction * (
                np.linalg.norm(t.extent[:2]) / 2
                + np.linalg.norm(o.extent[:2]) / 2
                + CONFIG.next_to_gap_m
            )
            end[2] = o.center[2]
            ambiguity.append("AMBIGUOUS_NEXT_TO")
        if relation == "in":
            ambiguity.append("IN_INTERPRETED_AS_TOP")
        pregrasp = grasp + [0, 0, CONFIG.pregrasp_lift_m]
        preplace = end + [0, 0, CONFIG.pregrasp_lift_m]
        changed = []
        how = self.fn_how(object_id)
        if how.get("max_carry_height_m") is not None:
            table = CONFIG.table_surface_z_m
            low = (
                table + how["max_carry_height_m"] - CONFIG.placement_gap_m + height / 2
            )
            for label, p in [("pregrasp", pregrasp), ("preplace", preplace)]:
                old = float(p[2])
                p[2] = max(old, low)
                if p[2] != old:
                    changed.append(dict(point=label, original_z=old, new_z=float(p[2])))
        return dict(
            object_id=object_id,
            target_id=target_id,
            relation=relation,
            position_B=end.tolist(),
            grasp=grasp.tolist(),
            pregrasp=pregrasp.tolist(),
            preplace=preplace.tolist(),
            ambiguity=ambiguity,
            lower_adjustments=changed,
            position_convention="EE hand body; primitive-based slide31 formula; no grasp transform fitted",
        )

    def fn_prompt(self, object_id: Any, weight: Any = None) -> Any:
        """Fn prompt using the frozen runtime contract."""
        w = weight or self.weight
        records = []
        sentences = []
        mapped = []
        unmapped = []
        for e in self.g.edges():
            if e["from"] != object_id or e["phase"] != "post-grasp":
                continue
            kind = e["kind"]
            if kind == "kinematic":
                if "slower" in e["label"]:
                    records.append(
                        dict(func="speed", s=-1, w=w, obj_name=None, dir=[0, 0, 0])
                    )
                    sentences.append("move slowly")
                if "lower" in e["label"]:
                    records.append(
                        dict(
                            func="cartesian_grad",
                            s=1,
                            w=w,
                            obj_name=None,
                            dir=[0, 0, -1],
                        )
                    )
                    sentences.append("move low")
            elif kind == "unsafe_spatial":
                name = primitive_record(self.g.node(e["to"]), self.g.words)["obj_name"]
                records.append(
                    dict(func="repel", s=1, w=w, obj_name=name, dir=[0, 0, 0])
                )
                sentences.append("stay away from " + name)
            else:
                unmapped.append(
                    dict(
                        edge=e,
                        reason="unmapped_to_gelato; executor orientation preserved",
                    )
                )
                continue
            mapped.append(e["id"])
        return dict(
            text=", ".join(sentences),
            records=records,
            mapped_edge_ids=mapped,
            unmapped=unmapped,
        )

    def fn_world(self, exclude: Any = None) -> Any:
        """Fn world using the frozen runtime contract."""
        exclude = (
            []
            if exclude is None
            else [exclude]
            if isinstance(exclude, int)
            else exclude
        )
        return dict(
            records=[
                primitive_record(n, self.g.words)
                for n in self.g.data["nodes"]
                if n["id"] not in exclude
            ],
            exclude=exclude,
            graph=self.g.kind,
            frame="robot_base",
            units="m",
        )
