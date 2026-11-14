"""Non-model service contract and geometry checks, runnable with unittest."""

from __future__ import annotations

from copy import deepcopy
import json
import threading
import unittest
import urllib.request

from scoop_service.server import make_server, modify


def request():
    return dict(start=[0.0, 0.0, 0.2], goal=[0.4, 0.0, 0.2],
                nominal=dict(planner="test", points=[[0.0, 0.0, 0.2], [0.4, 0.0, 0.2]]),
                obstacles=[], floor=0.1, table_height=0.0, max_height=0.5, constraints={})


class ServiceChecks(unittest.TestCase):
    def test_nominal_preserved_exactly(self):
        body = request()
        body["nominal"]["points"].insert(1, [0.1, 0.01, 0.25])
        original = deepcopy(body)
        out = modify(body)
        self.assertTrue(out["success"])
        self.assertEqual(out["points"], body["nominal"]["points"])
        self.assertFalse(out["info"]["changed"])
        self.assertEqual(body, original)
        self.assertGreater(out["info"]["checked"]["floor"]["points"], 2)
        self.assertGreaterEqual(out["info"]["checked"]["floor"]["minimum_margin_m"], 0)

    def test_thin_obstacle_between_samples_replanned(self):
        body = request()
        body["obstacles"] = [dict(center=[0.203, 0, 0.2], half=[0.000001, 0.05, 0.08])]
        out = modify(body, sample_spacing=0.01)
        self.assertTrue(out["success"], out)
        self.assertTrue(out["info"]["changed"])
        self.assertIn("obstacles", [v["constraint"] for v in out["info"]["nominal_violations"]])
        self.assertGreater(len(out["points"]), 2)

    def test_keep_out_is_full_height_column(self):
        body = request()
        body["nominal"]["points"] = [body["start"], [0.2, 0, 0.49], body["goal"]]
        body["constraints"]["keep_out"] = [dict(box=[[0.15, -0.05, 0.0], [0.25, 0.05, 0.01]], is_target=False)]
        out = modify(body)
        self.assertTrue(out["success"], out)
        self.assertTrue(out["info"]["changed"])
        self.assertTrue(any(abs(p[1]) > 0.05 for p in out["points"]))

    def test_refusal_has_empty_points(self):
        body = request()
        body["goal"][2] = 0.6
        body["nominal"]["points"][-1][2] = 0.6
        out = modify(body)
        self.assertFalse(out["success"])
        self.assertEqual(out["points"], [])
        self.assertEqual(out["status"], "refused_goal_violates_height")
        self.assertAlmostEqual(out["info"]["violations"][0]["excess_m"], 0.1)

    def test_invalid_start_and_goal_obstacle(self):
        body = request()
        body["obstacles"] = [dict(center=body["start"], half=[0.01, 0.01, 0.01])]
        self.assertEqual(modify(body)["status"], "refused_start_invalid")
        body["obstacles"][0]["center"] = body["goal"]
        self.assertEqual(modify(body)["status"], "no_path")

    def test_goal_keep_out_refusal(self):
        body = request()
        body["constraints"]["keep_out"] = [dict(box=[[0.35, -0.05, 0], [0.45, 0.05, 0.1]], is_target=False)]
        self.assertEqual(modify(body)["status"], "refused_goal_in_keep_out")

    def test_carry_height_formula_replans_and_reports_zero_change_assumption(self):
        body = request()
        body["constraints"]["max_carry_height_m"] = 0.15
        body["nominal"]["points"].insert(1, [0.2, 0.0, 0.4])
        out = modify(body)
        self.assertTrue(out["success"], out)
        self.assertTrue(out["info"]["changed"])
        reference = out["info"]["height_reference"]
        self.assertAlmostEqual(reference["tcp_ceiling_m"], 0.1 - 0.015 + 0.15)
        self.assertEqual(reference["clearance_source"], "service.assumed_clearance")
        self.assertTrue(any("--assumed-clearance" in value for value in out["info"]["assumptions"]))
        self.assertTrue(any("robot-base" in value for value in out["info"]["assumptions"]))
        self.assertIn("max_carry_height_m", out["info"]["applied"])
        self.assertTrue(all(p[2] <= reference["tcp_ceiling_m"] for p in out["points"]))

    def test_carry_height_metadata_overrides_service_assumption(self):
        body = request()
        body["constraints"]["max_carry_height_m"] = 0.15
        body["scoop"] = {"object_bottom_clearance_m": 0.02}
        out = modify(body, assumed_clearance=0.04)
        self.assertTrue(out["success"], out)
        reference = out["info"]["height_reference"]
        self.assertEqual(reference["object_bottom_clearance_m"], 0.02)
        self.assertAlmostEqual(reference["tcp_ceiling_m"], 0.23)
        self.assertEqual(reference["clearance_source"], "request.scoop.object_bottom_clearance_m")
        self.assertFalse(any("--assumed-clearance" in value for value in out["info"]["assumptions"]))
        self.assertTrue(any("robot-base" in value for value in out["info"]["assumptions"]))

    def test_carry_height_goal_refuses_against_converted_ceiling(self):
        body = request()
        body["constraints"]["max_carry_height_m"] = 0.11
        out = modify(body, assumed_clearance=0.02)
        self.assertEqual(out["status"], "refused_goal_violates_height")
        self.assertFalse(out["success"])
        violation = next(v for v in out["info"]["violations"] if v["constraint"] == "max_carry_height_m")
        self.assertAlmostEqual(violation["excess_m"], 0.01)
        self.assertEqual(out["points"], [])

    def test_target_keep_out_has_no_goal_exception(self):
        body = request()
        body["constraints"]["keep_out"] = [dict(box=[[0.35, -0.05, 0], [0.45, 0.05, 0.1]], is_target=True,
                                                  label="target bowl", text="open container")]
        out = modify(body)
        self.assertEqual(out["status"], "refused_goal_in_keep_out")
        self.assertTrue(out["info"]["conflict_with_target"])
        self.assertIn("target bowl", out["info"]["reason"])
        self.assertIn("open container", out["info"]["reason"])

    def test_keep_out_margin_can_refuse_otherwise_valid_goal(self):
        body = request()
        body["constraints"]["keep_out"] = [dict(box=[[0.405, -0.05, 0], [0.45, 0.05, 0.1]], is_target=False)]
        self.assertTrue(modify(body)["success"])
        out = modify(body, keep_out_xy_margin_m=0.01)
        self.assertEqual(out["status"], "refused_goal_in_keep_out")
        self.assertEqual(out["info"]["keep_out_xy_margin_m"], 0.01)
        self.assertFalse(out["info"]["conflict_with_target"])
        body["scoop"] = {"keep_out_xy_margin_m": 0.0}
        self.assertTrue(modify(body, keep_out_xy_margin_m=0.01)["success"])

    def test_metadata_and_clearance_validation(self):
        for metadata in ([], {"object_bottom_clearance_m": -1}, {"keep_out_xy_margin_m": float("inf")}):
            with self.subTest(metadata=metadata):
                body = request()
                body["scoop"] = metadata
                self.assertEqual(modify(body)["status"], "bad_request")

    def test_finite_budget_can_timeout(self):
        out = modify(request(), planning_timeout=1e-12)
        self.assertFalse(out["success"])
        self.assertEqual(out["status"], "timeout")
        self.assertEqual(out["points"], [])

    def test_invalid_shapes_nonfinite_and_disconnected_nominal(self):
        for key, value in [("start", [1, 2]), ("floor", float("nan")), ("constraints", [])]:
            with self.subTest(key=key):
                body = request()
                body[key] = value
                self.assertEqual(modify(body)["status"], "bad_request")
        body = request()
        body["nominal"]["points"][0][0] = 1e-8
        self.assertEqual(modify(body)["status"], "bad_request")
        body = request()
        body["obstacles"] = [dict(center=[0, 0, 0], half=[-1, 1, 1])]
        self.assertEqual(modify(body)["status"], "bad_request")

    def test_http_contract_and_invalid_json(self):
        server = make_server(port=0)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            with urllib.request.urlopen(base + "/v1/health", timeout=2) as response:
                self.assertEqual(json.load(response)["status"], "ok")
            for raw in (json.dumps(request()).encode(), b'{"start":NaN}'):
                req = urllib.request.Request(base + "/v1/modify", data=raw, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=2) as response:
                    out = json.load(response)
                self.assertEqual(set(out), {"points", "success", "status", "info"})
                if b"NaN" in raw:
                    self.assertEqual(out["status"], "bad_request")
                else:
                    self.assertTrue(out["success"])
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
