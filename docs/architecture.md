# Architecture

The language frontend produces data. Scene compilation, planning, execution and scoring consume explicit numerical inputs and saved witnesses.

```mermaid
flowchart TD
    I[Instruction and local scene graph] --> L[Replaceable language client or frozen rule grammar]
    L --> C[Canonical hard constraints and inherited graph constraints]
    C --> T[Initialized task and rigid attachment]
    T --> S[SCOOP joint-space planner]
    T --> B[GeoPF initial path and original GELATO fields]
    S --> J[Joint reference with frozen speed limits]
    B --> W[Original full-arm reference tracker]
    J --> E[Original force-limited MuJoCo executor]
    W --> E
    E --> F[Every full-world state and native contact witness]
    F --> P[Original physical gates]
    F --> H[Hard semantic gates: above, near, speed, height, tilt]
    F --> R[Payload replay]
    P --> O[Result JSON]
    H --> O
    R --> O
```

`scene/` loads and rigidly transforms graph inputs, compiles geometry and converts measured fingertip/hand targets. `language/` owns the exact hard-extraction template, schema and client protocol. `planner/` owns the native state predicate, RRT-Connect and retiming. `sim/` owns scene construction and both original controllers. `eval/` reads actual execution samples; no scoring gate is inferred from planning success. `baselines/` contains the imported original numerical paths. `tasks/` owns construction, fixed grasps and outcome-independent layout sampling.

The default client uses a CLI process in an empty temporary directory. Cached responses are keyed by exact prompt and schema; model/effort also bind the live adapter cache. A backend error remains an error. Only a schema failure receives the single registered retry.

Runtime code resolves inputs from command arguments, `SCOOP_REPOSITORY` and `SCOOP_DATA`. The old research repository and its stage drivers are outside the dependency graph. Submodules and downloaded assets have explicit pinned revisions; small frozen numerical witnesses live under `tests/fixtures`.

The experimental preference editor is added only after the base regression release. Its hard checks must call the same SCOOP state predicate.
