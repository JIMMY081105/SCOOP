# Pipeline integration

I check and, when needed, replan the TCP carry path using the pipeline's numeric
constraints. The carry service makes no language-model calls. The pipeline keeps
its grasping, IK and execution code. My guarantee covers the returned TCP
polyline under the supplied geometry and assumptions.

## Three steps

Keep `SCOOP/`, `opensplat3d/` and `multi-stage-memory-sim/` beside one another.
Use each repository's Python environment and the pipeline's normal asset setup.

1. From SCOOP, start the standard-library service:

   ```sh
   sh scoop_service/run_scoop_service.sh --planning-timeout 5
   ```

   PowerShell: `./scoop_service/run_scoop_service.ps1 --planning-timeout 5`.
   `PYTHON` selects an interpreter. Health: `GET /v1/health`, port 8773.

2. Try the unchanged pipeline. Start these commands in separate terminals:

   ```sh
   python -m gs_workbench.api scene-graph-stub
   python -m gs_workbench.api gateway --gelato-url http://127.0.0.1:8773
   ```

   Select `gelato` for the carry. Set the pick-place transport's `fallback: null`
   in a copy of `configs/live.yaml` and pass it with `--config`. Use `gateway`:
   `up` starts its own GELATO stand-in on the supplied port.

3. Apply `integration/multi-stage-memory-sim/scoop_transport.patch` as described
   in [its README](../integration/multi-stage-memory-sim/README.md). Select `scoop`
   under the pick-place skill in your configuration:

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

   API tasks also need `"options": {"transport": "scoop"}`. The explicit
   webdebug `--transport` choices retain their original values; use configuration
   or API selection. Existing defaults are unchanged.

## Constraint coverage

| Condition | Who checks it |
| --- | --- |
| Expanded obstacle boxes | SCOOP checks TCP points and segments, without expanding the boxes again. |
| `floor`, `max_height` | SCOOP checks TCP z in the robot-base world frame. |
| `max_carry_height_m` | SCOOP uses `TCP ceiling = floor - c + max_carry_height_m`. |
| `keep_out` | SCOOP checks each XY column at every height. Target boxes remain forbidden, including the goal. |
| `speed_scale` | The patched pick-place skill selects a conservative speed level, scales held motion, checks command speed at every control step and records actual TCP speed. The service does not execute timing. |
| `max_tilt_deg` | The patched skill fixes held IK orientation, checks FK tilt at every control step, and fails measured object-tilt excess. The service does not execute orientation. |
| IK and arm/environment collisions | The pipeline's existing discrete waypoint checks. |
| Self collision and actual TCP interpolation | No added guarantee: the existing query skips self collision, and joint interpolation may leave the checked polyline. |
| Payload footprint and slip | No guarantee from this service; the footprint is absent from the request and grasping uses physical contact. |

Set `c` through the client's `object_bottom_clearance_m` to match the skill's
`clearance` (default 0.015 m). The formula follows
`floor = table_height + tcp_to_object_bottom + clearance`. For the unchanged
GELATO client, set `--assumed-clearance`; the response records the assumption.
All geometry must share the robot-base world frame. The service cannot infer
missing transforms. Optional `keep_out_xy_margin_m` expands forbidden XY boxes.

A valid nominal path is returned unchanged with `info.changed=false`. Otherwise
I search a finite grid. The same checker validates candidates and the result,
using samples at most 5 mm apart plus analytic segment/box intersection. `info`
reports applied and unenforced conditions, counts, margins, violations and time.
I keep that service evidence separate from the skill's execution evidence.
Speed and tilt remain in `info.not_enforced_here`, because that list describes
only this position-path service. I do not change its behavior or default clients.

## Timing and held orientation in the patched skill

I configure `speed_levels: [1.0, 0.5]` inside the pipeline's `pick_place` skill.
I select the largest level no greater than the request, or the request itself
when it is below every level: `0.7 -> 0.5`, `0.3 -> 0.3`. I refuse invalid and
nonfinite fractions outside `(0, 1]`. The carry cap is `carry_speed * level`.
I keep the existing trapezoid and set its ramp to `0.3 / level` seconds, while
its cruise speed remains the carry cap. I stretch the whole carry duration by
`1 / level`, including acceleration and deceleration. The existing short-path
clamp uses that scaled ramp and speed. At level 1.0 the ramp remains 0.3 s and
default command bytes are unchanged. I also divide unseat, pull, lift and
touchdown durations by the level; approach, close, pauses and retreat keep
their timing.

I check each held control interval by FK, including segment boundaries, and
refuse carry peak speed above `cap * 1.10`. With a tilt request I require every
held IK point to converge at the fixed grasp quaternion. I take `R0` at grasp
closure and check the angle between `R(t) R0.T z` and world `z` at every control
step. World-vertical yaw does not count. I do not add a tilt tolerance or a QP.

I measure actual TCP speed and actual object rotation in simulation at every
physics step through touchdown, without changing live physics state. I report
the object's initial local +z tilt from world z separately. The relative
rotation test does not make an initially tilted object upright. A measured
object-tilt excess fails execution; missing evidence is `UNVERIFIED`. This is
detection after execution, not slip prevention or closed-loop correction.

I return `speed_scale_requested`, `speed_scale_applied`, `carry_speed_cap_mps`,
`held_segments`, per-segment `planned_motion` and `actual_motion`, the requested
tilt, maximum planned tilt with segment/step, and maximum actual object tilt.
The executor retains the raw numeric motion report and raw service evidence.

I set `constraints_applied=true` only for nonempty advice whose every key is
checked by service evidence or executed by the skill. `constraint_coverage`
names `service_checks`, `skill_enforces`, requested `unhandled` keys and
`not_guaranteed` properties. Unknown/text advice keeps the flag false. A key
echoed by another planner is not verification evidence. This is a statement
about supplied keys, not a guarantee about every robot safety property.

I retain self collision, arm collision between waypoints, deviations of the
interpolated TCP from the checked geometric polyline, and object slip as
limitations. FK speed/tilt checks do not add geometric collision checks.
Without either motion key, I retain the previous control-generation path and
do not attach the new per-step execution observer. The pipeline's
[integration notes](../../multi-stage-memory-sim/docs/scoop_integration.md)
describe the complete report fields and validation commands.

## Refusal and fallback

| Status | Meaning |
| --- | --- |
| `refused_goal_violates_height` | Goal violates a height bound. |
| `refused_goal_in_keep_out` | Goal enters a forbidden XY column. Target conflicts include a flag and label/text. |
| `refused_start_invalid` | Start violates a condition. |
| `no_path` | Obstructed goal or no checked route found. |
| `timeout` | Planning budget expired. |
| `bad_request` | Invalid request data. |

Failure returns `success=false` and no points. I recommend `fallback: null`.
The original `straight` fallback ignores scene geometry constraints. I verified
that it can execute a carry after SCOOP refuses it; disabling fallback stopped
motion. The patched skill applies speed/tilt advice to every selected transport,
but that does not restore the fallback's missing geometric verification.

## Optional language frontend

To point the separate text frontend at a Qwen server:

```sh
export SCOOP_LM_BACKEND=openai
export SCOOP_LM_URL=http://127.0.0.1:8000
```

PowerShell uses `$env:SCOOP_LM_BACKEND='openai'` and
`$env:SCOOP_LM_URL='http://127.0.0.1:8000'`. Optional `SCOOP_LM_MODEL` overrides
the first advertised model; `SCOOP_LM_API_KEY` supplies a key. Schema failures
get one retry, then an error. Network/authentication failures do not switch
backend. Real Qwen: **NOT TESTED**; its local fake server was checked.

My own text server starts with `sh llm_server/run_llm_server.sh --backend codex`
or `./llm_server/run_llm_server.ps1 --backend codex`, on port 8774. Replay uses
`--backend replay --replay-cache responses.json`. The `cached` client requires
an explicit `SCOOP_LM_CACHE` file. The default remains the original Codex client.
I checked 30 frozen replay examples and one live direct/HTTP parser pair, which
used two codex exec invocations. CLI-internal retries and provider token counts
are not visible. See [text-service details](../llm_server/README.md).

## Validation limits

Windows only; Linux: **NOT TESTED**. Set `MUJOCO_GL=glfw` on Windows; the original
`egl` default fails to import. The search has a five-second default budget and
no completeness guarantee. Scripts use portable paths and existing dependencies.
I completed nominal and replanned carries. In the latter artificial-constraint
test, 50 float32 TCP records at 0.04 s spacing and their connecting polyline had
zero measured violation; this is no continuous-time execution guarantee.

The independent checker imports no service checker:

```sh
python tools/verify_transport_reply.py --url http://127.0.0.1:8773 --carry-height 0.2 --output checks.json
```

The same command works in PowerShell.
