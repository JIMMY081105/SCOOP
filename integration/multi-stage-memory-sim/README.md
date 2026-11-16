# SCOOP in multi-stage-memory-sim (hand-path version)

This folder holds my changes to `multi-stage-memory-sim` that add SCOOP as a carry
planner. SCOOP checks the hand (TCP) path of the carry and replans it when it breaks
a constraint. It does not plan arm joints. Your existing IK, grasping and execution
code stays in charge of the motion.

| File | What it is |
| --- | --- |
| `scoop_transport.patch` | My pipeline changes, made against `main` at `d0ba97d`. 11 files, +488/−12. Default planner and fallback are unchanged. |
| [`../../scoop_service/`](../../scoop_service/) | The carry service. Python standard library only, port 8773. |
| [`../../docs/pipeline_integration.md`](../../docs/pipeline_integration.md) | Full guide: constraint coverage, refusal statuses, optional LLM client. |

## Steps

Keep `SCOOP/`, `opensplat3d/` and `multi-stage-memory-sim/` side by side.

1. Start the service, from `SCOOP/`:

   ```sh
   sh scoop_service/run_scoop_service.sh --planning-timeout 5
   curl http://127.0.0.1:8773/v1/health
   ```

   PowerShell: `./scoop_service/run_scoop_service.ps1 --planning-timeout 5`.

2. Apply the patch, from `multi-stage-memory-sim/`:

   ```sh
   git fetch origin
   git switch -c scoop-integration origin/main
   git apply --check ../SCOOP/integration/multi-stage-memory-sim/scoop_transport.patch
   git apply ../SCOOP/integration/multi-stage-memory-sim/scoop_transport.patch
   ```

   If `main` has moved past `d0ba97d` and the check fails, try `git apply -3` or
   apply it on `d0ba97d` and merge.

3. Select SCOOP for the pick-place carry in your config:

   ```yaml
   transport:
     name: select
     use: scoop
     fallback: null   # important, see below
     scoop:
       url: http://127.0.0.1:8773
       object_bottom_clearance_m: 0.015   # same as the skill's clearance
       keep_out_xy_margin_m: 0.0
   ```

   API tasks also need `"options": {"transport": "scoop"}`.

4. Check: `python -m pytest tests/test_scoop.py`. On Windows set `MUJOCO_GL=glfw`.

To try the service without the patch, point the existing GELATO client at it with
`python -m gs_workbench.api gateway --gelato-url http://127.0.0.1:8773` and select
`gelato` for the carry.

## Use `fallback: null`

With `fallback: straight`, a carry that SCOOP refuses is still executed along a
straight path that ignores the constraints. I reproduced this. With
`fallback: null`, the robot does not move and the step reports the refusal.

## What this version checks

| Constraint | This version |
| --- | --- |
| Obstacles (inflated boxes) | SCOOP checks every TCP point and the segments between them. |
| `floor`, `max_height` | SCOOP. |
| `max_carry_height_m` | SCOOP. TCP ceiling = `floor − clearance + max_carry_height_m`. A goal above it is refused. |
| `keep_out` | SCOOP. The TCP never enters a box's XY area, at any height. Target boxes are forbidden too; a goal inside one is refused. |
| `speed_scale` | Not yet. The skill carries at a fixed 0.12 m/s. I am adding it next. |
| `max_tilt_deg` | Not yet checked. The IK already holds the grasp orientation; I am adding the check next. |
| Whole arm | Your existing check of the arm against the scene at each carry waypoint. Nothing between waypoints and no self-collision. |

## What I verified

Windows 11, Python 3.12.6, MuJoCo 3.12.0, on a clean checkout of `d0ba97d`:

- The patch applies with no offsets.
- Full test suite with assets:
  - Without the patch: 125 passed, 9 failed, 4 errors. The failures are environment issues on my Windows machine (dm_robotics, rendering, missing debug files).
  - With the patch: all 32 new SCOOP tests pass, with the same 9 failures and 4 errors. In addition, `tests/test_webdebug.py::test_live_session_over_http` failed in one run. I have not yet confirmed whether the patch causes it; I will report back.
- End to end, using your seed-1 `test_carry_to_a_metric_goal` fixture with `use: scoop`:
  - `fallback: null`: the brick was placed 4.88 mm from the target.
  - With a keep-out over the target, SCOOP refused. `fallback: null` stopped the robot, and `fallback: straight` carried the brick anyway.
- Not tested: Linux, and a real Qwen server for the optional LLM client.

The patch was first built on `dc81ea4`. I carried it to `d0ba97d` without changing
its content; only line offsets moved. The service is at the SCOOP commit of this
folder.
