# Pipeline integration

I check and, when needed, replan the TCP carry path after grasping. I use the
pipeline's numeric scene constraints without a language model. This task space
service checks its returned polyline. The pipeline still solves IK and checks
its existing discrete arm and payload collision conditions. Actual execution,
grasp slip, speed and object tilt require separate checks.

## Three steps

Keep `SCOOP/`, `opensplat3d/` and `multi-stage-memory-sim/` beside one another.
Use each repository's Python environment. No new service dependency is needed.

1. Start SCOOP from its repository:

   ```sh
   sh scoop_service/run_scoop_service.sh --planning-timeout 5
   ```

   PowerShell: `./scoop_service/run_scoop_service.ps1 --planning-timeout 5`.
   Set `PYTHON` to select an interpreter. Health is `GET /v1/health` on port 8773.

2. Try the unchanged pipeline's GELATO client. Start its scene graph stand-in
   separately, then start the gateway with SCOOP's address:

   ```sh
   python -m gs_workbench.api scene-graph-stub
   python -m gs_workbench.api gateway --gelato-url http://127.0.0.1:8773
   ```

   Run those two commands in separate terminals. Select `gelato` for the carry.
   I use `gateway`, because `up` also starts a GELATO stand-in on the supplied
   port. Configure the carry selector with `fallback: null` before trying hard
   constraints. Keep the pipeline's normal asset setup.

3. Apply the local integration patch using its `PATCH_README.md`, then select
   `scoop` in the carry configuration or task options. The patch and selector
   wiring are supplied by the patch. Existing defaults stay unchanged. The
   service address for the new client is port 8773.

   ```yaml
   transport:
     name: select
     use: scoop
     fallback: null
     scoop:
       url: http://127.0.0.1:8773
       object_bottom_clearance_m: 0.015
       keep_out_xy_margin_m: 0.0
   ```

   This belongs under the pick-place skill in a copy of `configs/live.yaml`.
   API tasks must also select `"options": {"transport": "scoop"}`. The explicit
   webdebug `--transport` argument still has its original choices; use the
   configuration or API selection for SCOOP.

## Constraint coverage

| Condition | Who checks it |
| --- | --- |
| Supplied expanded obstacle boxes | SCOOP checks the returned TCP points and segments; it does not expand them again. |
| `floor`, `max_height` | SCOOP checks TCP z in the robot-base world frame. |
| `max_carry_height_m` | SCOOP checks TCP z against `floor - object_bottom_clearance_m + max_carry_height_m`. |
| Ordinary `keep_out` | SCOOP checks the TCP against each box's XY projection at every height. No payload footprint is provided. |
| `keep_out.is_target=true` | The target stays forbidden. A conflicting goal is refused and reports `conflict_with_target=true` with its label/text. |
| `speed_scale` | Currently no executor applies it. The position-only service cannot control timing. |
| `max_tilt_deg` | Currently no explicit object-tilt threshold check. Holding the hand orientation does not prove object uprightness. |
| Arm/environment collision and IK | Existing pipeline skill checks at discrete planning waypoints. |
| Self collision, continuous executed TCP compliance, slip prevention | No guarantee from this service or the current discrete pipeline checks. |

The response `info` lists `applied`, `not_enforced_here`, sample counts, minimum
margins, violations and `planning_time_s`. A compliant nominal path is returned
unchanged with `changed=false`. Otherwise I search a finite grid and check every
candidate with the same checker. Segment sampling is at most 5 mm by default;
analytic segment/box intersection also detects thinner boxes.

The client's `object_bottom_clearance_m` must match the skill's `clearance`
(default 0.015 m). It sends this as optional `scoop` metadata. With the unchanged
GELATO client, set the service's `--assumed-clearance` to the skill's value; the
response records this assumption. The formula follows
`floor = table_height + tcp_to_object_bottom + clearance`. The audited pipeline
uses the robot-base world frame for all geometry. Other callers must align those
frames; the service cannot infer a missing transform. An optional
`keep_out_xy_margin_m` expands forbidden XY boxes (default 0). I cannot derive
the carried object's footprint from this request.

I include an independent check script that imports no service checker:

```sh
python tools/verify_transport_reply.py --url http://127.0.0.1:8773 --carry-height 0.2 --output checks.json
```

The same Python command works in PowerShell. It checks fixed integration
witnesses, including invalid nominal paths and refused goals.

## Refusals and fallback

| Status | Meaning |
| --- | --- |
| `refused_goal_violates_height` | The goal violates a supported height bound. |
| `refused_goal_in_keep_out` | The goal is in a forbidden XY column. |
| `refused_start_invalid` | The start already violates a path condition. |
| `no_path` | The goal is obstructed or the finite search found no checked path. |
| `timeout` | The planning budget expired. |
| `bad_request` | Malformed, nonfinite or unsupported request data. |

Failure always has `success=false` and no points. I recommend `fallback: null`.
The existing `straight` fallback ignores scene constraints and may replace a
refusal with a successful carry. The skill can also try a fallback after IK or
collision failure. Neither default is changed by the service.

## Language frontend and limits

The carry service never calls a language model. The optional replaceable text
frontend is pending its later implementation decision. Real Qwen: **NOT TESTED**.

Current validation is Windows only; Linux: **NOT TESTED**. On Windows set
`MUJOCO_GL=glfw` in the pipeline process; its default `egl` fails to import.
The service uses the standard library and portable paths. The search has a
five-second default budget and no completeness guarantee. I completed one
unchanged nominal carry and one replanned carry using an artificial keep-out
box for integration testing. Both placed the object. The latter's 50 recorded
TCP samples, 0.04 s apart, and their connecting polyline had zero measured
violation. This is a result for those float32 records, not a continuous-time
execution guarantee. The service and new client use `perf_counter` for timing.
