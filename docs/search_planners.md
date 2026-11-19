# Search planner comparison

`scoop.planner.registry.PLANNERS` exposes `plan(out, seed, settings)` for `rrt`,
`rrt-opt`, `astar`, and `lazy-astar`. GCS is reserved for a future implementation.
The frozen joint planner, state predicate, configuration, execution, and scoring
implementations remain unchanged. Goal hashes bind the ordered float64 IK goals
observed during each planner's original goal-generation call.

`tools/compare_planners.py` accepts `--manifest`, `--root`, `--planner`,
`--settings`, `--phase dev|test`, `--config-id`, and optional `--execute`.
Use the pinned Windows environment, including `psutil`, for resource monitoring.
Development runs accept only v5 inputs. A run directory is created once and is
never overwritten. Planning and execution share a hard subprocess timeout of
the planning budget plus 120 seconds. The guard follows the owned process tree,
including the Windows virtual-environment launcher, by PID and creation time.
It suspends owned children when available memory falls below 2 GB or battery
power falls below 25%, and stops on a disk floor or a 2 GB worker memory limit.
Paused time remains part of the hard wall-clock timeout and is reported.

Test runs additionally require `prereg/search_planners_test.json` and a
`prereg/GO_S3.json` receipt binding its SHA256. Settings must match the frozen
planner entry and every test budget must equal 575 seconds. Campaign order and
authorization receipts are managed outside the repository. No language frontend
is invoked; each input is the existing compiled spec with only `planner` and
`planner_settings` added.

Every planned reference independently checks every saved `q` with the frozen
`StateChecker.valid`, matching the samples produced by the frozen planner.
Additional midpoint checks caused by applying `edge` again to dense neighbors
are reported as `strict_midpoint_ok` and `strict_midpoint_failures` for all four
planners, including RRT; they are diagnostics and do not gate execution.
The `q` and `robot_pos` arrays feed the shared path metrics;
`link4` heights are recomputed by FK at each waypoint. Certification and metric
collection occur after the recorded planner elapsed time. `state_queries` counts
the planner's checks, while the independent certificate records its own checks.
The frozen RRT's `post_s` includes its shortcut, retiming, and writing after search;
the enhanced planners' `post_s` is the shared optimizer's reported time, with the
RRT-opt frozen shortcut also reported separately in `joint_plan.json`.

Collinear compression proposes merged spans and accepts each through the supplied
edge predicate. A rejected span or exhausted budget preserves the input span.
Every completed optimization stage is certified through the original `edge`.
Failure restores the previous stage and records the rollback stage. These checks
count toward `post_predicate_calls`; exhausted budget preserves the last verified
path. The finalizer and frozen checker remain unchanged.
Two-point straight paths skip optimization; a zero predicate budget preserves
every input waypoint for the P0 control. Final certification is still required.
`joint_length_uniform` uses all-one joint weights for comparisons across settings;
`joint_length_weighted` retains each configuration's reporting weights.

Execution follows the existing CLI sequence: `execute`, `measure`, save the
execution result, `payload replay`, and save the combined result. `SAFE_DONE`
and `SAFE_DONE_plus_payload` retain their original definitions. `status` records
planning status, and `executed`/the gate fields record actual execution. The
first failure follows the original three physical gates, endpoint, applicable
semantic gates, then payload. `measured_intent` is excluded from this reporting
order because it is not a SAFE_DONE gate in the frozen scorer.

Results append to `results/dev.jsonl` or `results/test.jsonl`; matching CSV files
are regenerated under a file lock. Each row binds the source spec hash, seed,
configuration, goal hash, quality metrics, resources, and output directory.
`tools/check_frozen_files.py` rejects changed or missing original files using a
separately saved checksum manifest. Tests include numeric and collision
corruption, goal-hash corruption, deterministic NPZ checks, timeout termination,
and rejection of invalid phase/budget combinations.
