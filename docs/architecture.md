# SCOOP architecture

SCOOP compiles an instruction and a local scene into a task specification. The planner writes a timed joint reference, MuJoCo executes it, and the evaluator scores the recorded states and contacts.

## Package layout

```text
scoop/
  core/             config.py, io.py, paths.py, assets.py
  checking/         state.py, cached.py, clearance.py
  planners/         rrt_connect.py, lattice.py, registry.py, gcs/
  optimize/         shortcut.py, shortcut_cached.py, timing.py, metrics.py
  execution/        scene building, state access and native controllers
  evaluation/       execution measurement, semantic gates, payload replay and scoring
  language/         instruction extraction, rules and client adapters
  tasks/            task specs, scene/, layouts and grasps
  service/          HTTP carry-path checking and replanning
  experimental/     baselines/ and hybrid/
  cli.py
scoop_service/      compatible imports and service launchers
tools/  tests/  docs/  examples/  integration/
```

| Package | Responsibility |
| --- | --- |
| core | Supplies the frozen configuration, file helpers, repository paths and verified assets. |
| checking | Tests configurations and edges with the native state checker. Provides exact-key caching and a separate clearance probe. |
| planners | Searches joint space with RRT-Connect, A* or Lazy A*. The registry names the available planning entry points. |
| optimize | Shortcuts candidate paths, verifies changes, measures path geometry and writes the time reference. |
| execution | Builds MuJoCo scenes, initializes states and runs the joint and Cartesian controllers. |
| evaluation | Measures physical and semantic gates from execution samples and replays the carried payload against the scene. |
| language | Defines the hard-constraint schema, rule extraction and interchangeable language clients. |
| tasks | Builds portable task specifications with geometry, start states, goals and grasp data. |
| service | Offers the HTTP carry-path interface used by the integration. |
| experimental | Holds the original GELATO and GeoPF baselines and the hybrid soft-preference workflow. |

## Call flow

```mermaid
flowchart LR
    I[Instruction and local scene graph] --> C[Hard constraints]
    C --> T[Task specification]
    T --> P[Motion planner]
    P --> O[Path optimization]
    P <--> V[State and edge checks]
    O <--> V
    O --> R[Reference timing]
    R --> E[Native MuJoCo execution]
    E --> S[Physical, semantic and payload scores]
```

The CLI uses the frozen RRT-Connect path for SCOOP runs. The comparison tools use the registry to select from the available planners. Each registry entry accepts `plan(out, seed, settings)`. The registry maps `rrt-opt2` and `lazy-astar2` to the same implementations as `rrt-opt-cached` and `lazy-astar-cached`.

The RRT reference keeps its embedded timing code. The other registered planners use `optimize/timing.py`. Both write references under the existing segment-speed and joint-speed limits. Execution saves the full-world state and contact evidence used by the scoring gates.

The experimental hybrid passes soft preferences and scene geometry to GELATO. Bounded IK and the existing state and speed checks determine whether the edited reference can run. Its execution and scoring use the same controllers and gates.

## Read these files first

1. `PlannerConfig` defines the numerical policy, including edge sampling, time budget and speed limits. [core/config.py](../scoop/core/config.py)
2. `StateChecker.valid`, `edge` and `goal_states` implement state and transition validity and solve for joint goals. [checking/state.py](../scoop/checking/state.py)
3. `search` and `plan` follow the frozen RRT-Connect path from search through reference writing. [planners/rrt_connect.py](../scoop/planners/rrt_connect.py)
4. `lattice_search` implements eager and lazy A* over the same joint lattice. [planners/lattice.py](../scoop/planners/lattice.py)
5. `PLANNERS` maps names to planning entry points. [planners/registry.py](../scoop/planners/registry.py)
6. The shortcut modules show the original optimizer and the variant with cached checks and clearance. [optimize/shortcut.py](../scoop/optimize/shortcut.py), [optimize/shortcut_cached.py](../scoop/optimize/shortcut_cached.py), [checking/cached.py](../scoop/checking/cached.py), [checking/clearance.py](../scoop/checking/clearance.py)
7. `finalize` densifies and times a path and writes its trajectory files. [optimize/timing.py](../scoop/optimize/timing.py)
8. `execute`, `measure` and `replay` run the trajectory, apply the execution gates and check payload contacts. [execution/joint.py](../scoop/execution/joint.py), [evaluation/execution.py](../scoop/evaluation/execution.py), [evaluation/semantic.py](../scoop/evaluation/semantic.py), [evaluation/payload.py](../scoop/evaluation/payload.py)
9. `run` connects instruction extraction, planning, execution and scoring through the command line. [cli.py](../scoop/cli.py)

Runtime inputs come from arguments, `SCOOP_REPOSITORY` and `SCOOP_DATA`. The test fixtures carry small frozen numerical witnesses, and asset preparation verifies pinned meshes. Historical imports resolve through compatibility modules. [Import migration](MIGRATION.md)
