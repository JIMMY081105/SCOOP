# SCOOP carry integration: speed and held tilt

I add SCOOP as an optional TCP carry planner in `multi-stage-memory-sim` and
execute `speed_scale` and `max_tilt_deg` in its pick-place skill. I keep the
existing grasp planner, IK, trajectory generator and planner/fallback defaults.
The service remains a geometry checker and replanner; it makes no model calls.

| File | Purpose |
| --- | --- |
| `scoop_transport.patch` | Cumulative pipeline changes against `main` at `ee2f632`, including hand paths, held motion and tests. |
| [`../../scoop_service/`](../../scoop_service/) | Standard-library carry service on port 8773; behavior unchanged. |
| [`../../docs/pipeline_integration.md`](../../docs/pipeline_integration.md) | Service, coverage, refusal and execution guide. |

## Setup

I keep `SCOOP/`, `opensplat3d/` and `multi-stage-memory-sim/` beside each other.
I use each repository's existing environment and the pipeline's downloaded assets.

1. From `SCOOP/` I start the geometry service:

   ```sh
   sh scoop_service/run_scoop_service.sh --planning-timeout 5
   curl http://127.0.0.1:8773/v1/health
   ```

   In PowerShell I use `./scoop_service/run_scoop_service.ps1 --planning-timeout 5`.

2. From a clean `multi-stage-memory-sim/` checkout I apply the cumulative patch:

   ```sh
   git fetch origin
   git switch -c scoop-integration origin/main
   git apply --check ../SCOOP/integration/multi-stage-memory-sim/scoop_transport.patch
   git apply ../SCOOP/integration/multi-stage-memory-sim/scoop_transport.patch
   ```

   I check the target revision before applying. If a newer main rejects the
   patch, I review that difference before changing it. I make no remote writes.

3. Inside the `pick_place` skill entry I configure:

   ```yaml
   carry_speed: 0.12
   speed_levels: [1.0, 0.5]
   clearance: 0.015
   transport:
     name: select
     use: scoop
     fallback: null
     scoop:
       url: http://127.0.0.1:8773
       object_bottom_clearance_m: 0.015
       keep_out_xy_margin_m: 0.0
   ```

   For API tasks I send `options: {transport: scoop}` and carry advice such as
   `constraints: {speed_scale: 0.5, max_tilt_deg: 15}`. I match the service-client
   clearance to the skill. I use local scene-graph fixtures for this wiring;
   no language model or live scene server is needed.

## Coverage

| Condition | What I check or execute |
| --- | --- |
| Expanded obstacles, floor, max height | The service checks TCP points and segments. |
| Carry-height bound, keep-out | The service checks supplied geometry, including target conflicts. |
| Speed scale | The skill rounds down to a configured level, scales held motion and checks carry command speed. |
| Tilt limit | The skill fixes held IK orientation, checks every control step and fails measured object-tilt excess. |
| Arm collision | Existing checks at joint waypoints. |
| Self collision, arm collision between waypoints, object slip | No prevention guarantee. |

I keep `speed_scale` and `max_tilt_deg` in the service's `not_enforced_here`.
That list refers only to the service. The skill reports its own enforcement in
`constraint_coverage.skill_enforces`, alongside `service_checks`, requested
`unhandled` keys and `not_guaranteed` properties. I report
`constraints_applied=true` only when every supplied key is checked or executed.
A planner merely echoing a key does not establish coverage.

I choose the largest speed level at or below the request; below all levels I
use the request itself. Invalid fractions are refused. I reuse the existing
trapezoid with ramp `0.3 / scale` seconds and cruise speed `carry_speed * scale`.
I stretch the whole carry duration by the inverse scale, including ramps, and
retain the existing short-path clamp. At scale 1.0 the original 0.3 s ramp and
default command bytes are unchanged. I also divide unseat/pull/lift/touchdown
times by the chosen scale and retain empty-hand motion and pause timing. I check every held
command by FK, including each segment's first interval, and refuse carry peak
speed above `carry_speed * scale * 1.10`. I record actual TCP speed separately.

For tilt I take the hand's rotation at closure as `R0` and measure the angle of
`R(t) R0.T z` from world z. Yaw around world z is ignored. I require held IK
convergence and refuse any per-step tilt above the requested bound. I also
measure actual object rotation relative to closure at every physics step in
simulation. An excess fails the probe even if the object reaches its target;
I retain the positional outcome and reason. Missing evidence is `UNVERIFIED`.
I report the object's initial local +z tilt separately. The relative limit
does not establish semantic uprightness for an initially tilted object.

## Validation

I set `MUJOCO_GL=glfw` on Windows and `GSWB_ASSETS` to the downloaded assets.
I run:

```sh
python -m pytest tests/test_speed_tilt.py tests/test_scoop.py tests/test_config.py
python -m pytest tests
```

I compare raw command-array SHA256 values with no speed/tilt advice before
and after the change. I compare normal and slow FK speeds on exactly the same
service path, include per-segment durations, and use independent per-physics-step
simulator records for actual speed and object tilt. I inject an otherwise
reachable 20-degree Panda carry command to prove refusal at a 15-degree limit.
Only the test's tilt gate is then disabled to prove the same plan is allowed;
I restore all test overrides. I use `constraints_of` with a local fixture to
verify scene-graph forwarding. The live HTTP contract test explicitly includes
`scoop` in its exact transport set.

I also checked the update on the current main after its live-session and
recorder changes. With a half-speed request the carry lasted 1.52 to 3.04 s,
and its mean FK speed ratio was 0.500001; the default command bytes matched
the hand-path baseline. I retain the earlier fixed-ramp failure as historical
evidence, followed by the approved whole-profile timing correction.

I re-ran the service tests and frozen planning, full-state, cached-language and
baseline regressions: 59 passed, with no failures, errors or skips. No external
language-model call is part of this validation. I preserve the existing
asset/environment failures in the pipeline suite as a comparison baseline.

## Known limitations

I use `fallback: null` for hard geometry constraints. Straight fallback can
still execute geometry refused by SCOOP. The skill's motion rules apply across
transport choices, but do not restore that geometric guarantee.

I scale the ramps as well as the cruise so a half-speed carry lasts twice as
long. I verify average and peak FK speeds on the same path with the original
acceptance thresholds. Actual simulator speeds remain separately reported.

I do not add whole-arm planning, self collision, collision checks between arm
waypoints, a QP, slip prevention or continuous-time execution guarantees.
Holding the hand orientation does not prevent an object slipping inside the
gripper; I can detect a measured tilt failure after execution. FK motion checks
do not prove that the interpolated TCP remains on the checked geometric path.
Linux and real hardware have not been tested in this update.
