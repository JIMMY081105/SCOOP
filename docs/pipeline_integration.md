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
| `speed_scale` | The current skill does not apply it. A position-only service cannot set execution timing. |
| `max_tilt_deg` | No explicit object-tilt check. Holding the hand orientation does not prove object uprightness. |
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
The pipeline reports partial coverage conservatively.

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
The original `straight` fallback ignores scene constraints. I verified that it
can execute a carry after SCOOP refuses it; disabling fallback stopped motion.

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
