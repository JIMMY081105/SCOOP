"""Compile local grounding, geometry and graph constraints with measured TCP targets."""

from __future__ import annotations
from scoop.core.config import CONFIG
from typing import Any
import copy
import numpy as np
from scoop.execution.scene import primitive_record
from scoop.tasks.scene.base_functions import Functions
from scoop.core.io import sha


class FunctionsV2(Functions):
    def __init__(
        self, graph: Any, *, tcp: Any = False, lower_carry: Any = False, **kwargs: Any
    ) -> Any:
        """Init using the frozen runtime contract."""
        super().__init__(graph, **kwargs)
        self.tcp = tcp
        self.lower_carry = lower_carry
        if lower_carry and (not tcp):
            raise ValueError(
                "Carrying-height policy requires measured TCP hand targets"
            )

    def fn_place(self, object_id: Any, target_id: Any, relation: Any = "top") -> Any:
        """Fn place using the frozen runtime contract."""
        result = super().fn_place(object_id, target_id, relation)
        if self.tcp:
            from scoop.tasks.scene.tcp import convert_position

            result = convert_position(result)
            result["position_convention"] = (
                "Measured TCP: placement formulas define fingertip pad center P_tip; hand targets use measured axial TCP and pad table-floor bound"
            )
            if self.lower_carry:
                from scoop.tasks.scene.height import lower_position

                result = lower_position(
                    result,
                    primitive_record(self.g.node(object_id), self.g.words),
                    self.fn_how(object_id),
                )
        return result

    def fn_find(self, words: Any, force_server: Any = False) -> Any:
        """Fn find using the frozen runtime contract."""
        if force_server:
            raise ValueError("Live scene queries are disabled")
        local = self.g.find(words)
        result = copy.deepcopy(local)
        result["id"] = result["matches"][0]["id"]
        result["ambiguous"] = (
            result.get("source") == "local_word_match"
            and len(result["matches"]) > 1
            and (
                result["matches"][0]["text_match"] - result["matches"][1]["text_match"]
                < CONFIG.language_ambiguity_gap
            )
        )
        if result["ambiguous"]:
            result.update(
                ambiguity="AMBIGUOUS_REF",
                candidate_ids=[m["id"] for m in result["matches"]],
                decision="retain deterministic first-ranked local candidate; offline query only",
            )
        for m in result["matches"]:
            m["uncertain"] = bool(self.g.node(m["id"])["word"].get("uncertain"))
        return result

    def fn_world(self, exclude: Any = None) -> Any:
        """Fn world using the frozen runtime contract."""
        excluded = (
            []
            if exclude is None
            else [exclude]
            if isinstance(exclude, int)
            else exclude
        )
        exported = {int(e["f_label"]): e for e in self.g.exported}
        records = []
        for n in self.g.data["nodes"]:
            if n["id"] in excluded:
                continue
            e = exported[n["id"]]
            record = primitive_record(n, self.g.words)
            record["object_type"] = e["type"].lower()
            size = np.asarray(e["mujoco"]["size"])
            if record["object_type"] == "cylinder":
                record["extent"] = [
                    float(2 * size[0]),
                    float(2 * size[0]),
                    float(2 * size[1]),
                ]
            elif record["object_type"] == "sphere":
                record["extent"] = [float(2 * size[0])] * 3
            else:
                record["extent"] = (2 * size).tolist()
            if record["object_type"] == "plane":
                record["extent"][2] = 0.01
            record["exported_source"] = str(self.g.exported_path)
            record["exported_f_label"] = n["id"]
            records.append(record)
        return dict(
            records=records,
            exclude=excluded,
            graph=self.g.kind,
            frame="robot_base",
            units="m",
            source="exported_objects.json with current graph rigid poses",
            source_sha256=sha(self.g.exported_path),
        )
