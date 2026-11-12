# Architecture

The language frontend produces data. Scene compilation, planning, execution and scoring consume explicit numerical inputs and saved witnesses.

```mermaid
flowchart TD
    I[Instruction and local scene graph] --> L[Replaceable language client or frozen rule grammar]
    L --> C[Canonical hard constraints and inherited graph constraints]
    C --> T[Initialized task and rigid attachment]
    T --> S[SCOOP joint-space planner]
    I --> PR[Separate optional soft preferences]
    S --> SG[Original GELATO editing the safe Cartesian path]
    PR --> SG
    SG --> IK[Bounded pose IK]
    IK --> MX[Joint and clock mixture with descending alpha]
    S --> MX
    C --> HC[Same dense native state and speed checks]
    MX --> HC
    HC -->|Reject and try next alpha| MX
    HC -->|Accept| J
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

The experimental editor was introduced after the validated base release. GELATO receives soft records and scene geometry. Hard records remain in the SCOOP checker. Every mixed joint edge is sampled at the original maximum joint step, with additional hand/body and joint-speed checks; a zero mixture retains the original numerical reference exactly. Execution and scoring use the original controller and gates. The complete cached hybrid example and hard-gate regressions pass. The completed primary comparison and separately labelled POST-HOC diagnostic are documented in [results](results.md). The diagnostic uses an isolated external policy wrapper; the shipped default retains the primary speed policy.
