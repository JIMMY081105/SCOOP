# SCOOP

SCOOP turns a scene graph and a language instruction into a constrained robot joint path; GELATO is available as an original trajectory-editing baseline and, in the experimental hybrid, a soft-preference editor.

## Code structure

SCOOP groups state checking, search, optimization, execution and scoring in separate packages. See the [architecture and reading order](docs/architecture.md) and [import migration table](docs/MIGRATION.md).

To use SCOOP as the carry planner in `multi-stage-memory-sim`, see [integration/multi-stage-memory-sim](integration/multi-stage-memory-sim/README.md).

Release tags are issued only after the package passes its regression gates. Historical results below are frozen source results.

| Frozen evaluation | SCOOP | Comparison |
| --- | ---: | ---: |
| Held-out reference-constraint tasks | 22/26 | GeoPF → GELATO: 1/26 |
| Language extraction, including refusals | 30/30 | Exact canonical answers |
| End-to-end feasible language tasks | 8/15 | Native GELATO parsing: 3/15 |

Definitions, provenance, additional payload checks and limits are in [results](docs/results.md). Regression agreement and extraction accuracy are different measurements.

## 1. Install

The verified runtime is **Windows x64, Python 3.12.6, MuJoCo 3.12.0**. NumPy and SciPy are pinned to the frozen numerical environment. The original full-arm baseline tracker also checks the verified NumPy/OpenBLAS build. Other operating systems are unverified.

Both SCOOP and its opensplat3d dependency are private. Your account needs read access to both repositories.

For the registered local validation, connect AC power and keep at least 1.5 GiB available memory for each serial unit. Use the same single-thread CPU settings:

```powershell
git clone https://github.com/JIMMY081105/SCOOP.git
cd SCOOP
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:NUMBA_NUM_THREADS="1"
$env:SCOOP_ENFORCE_RESOURCE_GATES="1"
git -c core.longpaths=true submodule update --init third_party/opensplat3d third_party/geopf
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m scoop.assets
.\.venv\Scripts\python.exe -m pytest
```

Run `python --version` with Python 3.12.6 selected. The command-scoped Git setting accommodates the upstream submodule's long filenames on Windows. The asset command obtains pinned Panda files and copies the pinned exported object meshes, verifying every checksum. Offline scene queries use the supplied graph rules and NumPy.

## 2. Run the complete example

From the repository root:

```powershell
.\.venv\Scripts\python.exe examples/run_frozen.py
```

The example replays a cached language reply, compiles its hard constraints, plans a fresh joint path, executes the original controller and scores the resulting full world states. The initialized scene, attachment and measured baseline speed are frozen example inputs. The graph snapshot matches the cached prompt exactly.

The command prints its output directory and `SAFE_DONE`. Open `extraction.json`, `spec.json`, `whole_reference.npz`, `native/full_states.npz`, `result.json` and `payload.json` there to inspect the complete chain.

## 3. Choose a method

```powershell
scoop run --scene <graph_dir> --instruction "..." --method scoop
```

| Method | Behaviour |
| --- | --- |
| `scoop` | Hard-constraint extraction, native state checks, joint-space RRT-Connect, shortcuts and speed-limited retiming. |
| `gelato-rule` | Map the compiled graph constraints to the original GELATO records, then execute the original full-arm tracker. |
| `gelato-native` | Let the replaceable language client parse the instruction into native GELATO records. |
| `geopf` | Generate and execute the common GeoPF initial path. |
| `hybrid` | Experimental: edit a safe SCOOP path using only GELATO soft preferences, then accept the largest hard-checked joint mixture. |

The default hard extractor uses the Codex CLI adapter. `--parser rule` selects the frozen rule grammar. `--cache <request.json>` replays an exact cached hard-extraction request; `--gelato-cache <reply.json>` supplies cached native GELATO records. Tests use cached replies only.

The validated base package is available at tag `v0.1`. The experimental hybrid is evaluated in the primary comparison, with a separately labelled POST-HOC diagnostic in [results](docs/results.md). Release tags require fresh-clone acceptance. Run the authored cached hybrid example with:

```powershell
.\.venv\Scripts\python.exe examples/run_hybrid.py
```

Use `--preference "a bit faster"` to keep an optional motion request separate from the hard task, and `--preference-cache examples/faster.json` to replay its cached soft answer. Without a separate preference, the default hybrid language frontend uses a copied hard schema extended with `preferences`. Hard restrictions still pass through the original compiler and gates. See [hybrid usage and limits](docs/hybrid.md).

Implement `scoop.language.client.JSONClient.complete_json()` to use another backend. The default adapter accepts `SCOOP_CODEX_EXECUTABLE`, `SCOOP_CODEX_MODEL` and `SCOOP_CODEX_EFFORT`; it runs structured extraction in an empty temporary directory. See the [official CLI documentation](https://learn.chatgpt.com/docs/developer-commands#codex-exec).

## 4. Connect a new scene

Supply a graph directory containing `scene_graph.json`, `words.json` and `exported_objects.json`. Use robot-base coordinates, metres and scalar-first quaternions. The required fields and primitive-size conventions are in [scene graph format](docs/scene_graph_format.md).

`--exports <exported_objects.json>` explicitly selects registration metadata stored elsewhere. A separate mesh directory does not override the graph's own registration file.

Supply either:

- `--sim-scene <directory>` with a Panda `scene.xml`, `settled_state.npz` and `scene_report.json`; or
- `--mesh-scene <directory>` with the exported object `scene.xml` and meshes, which the scene builder combines with the pinned Panda.

`--task <spec.json>` accepts an already initialized task and resolves its input paths relative to that file. The example shows this format. Set `SCOOP_DATA` for a separate writable data/cache directory and `SCOOP_REPOSITORY` when locating submodules outside an editable checkout.

Rigid layout changes use `Graph.apply_motion()` and the registered `Sampler`. The next-to constructor tries the frozen alternating ring order and validates table margin, separation, reach and keepout at the endpoint. Keep scene geometry, the settled state and graph poses bound to the same layout.

Write an instruction that identifies one carried object and a destination, then states any additional hard restrictions. For example: `Move the green can next to the magazine, without passing over the power drill.` Existing post-grasp graph constraints are inherited. Ambiguous or infeasible requests are reported before execution. Task construction also retains the registered layout filters, including activity of explicit keepout regions along the straight path; an inactive region can therefore cause a layout refusal. Inspect `construction.json` for the specific checks. An already initialized `--task` uses its supplied physical inputs.

## 5. Read the outputs

| Output or gate | Meaning |
| --- | --- |
| `extraction.json` | Reply, compiled hard constraints and frozen prompt-template hash. |
| `spec.json` | Initialized physical task and the constraints used for scoring. |
| `whole_reference.npz` | Joint positions, timestamps, hand positions and scalar-first quaternions. |
| `native/full_states.npz` | Every executed full-world `qpos` and its timestamp. |
| `tracking` | Original RMS hand tracking error is below its registered threshold. |
| `no_arm_contacts` | No disallowed sampled robot contacts. |
| `positive_sampled_clearance` | Original native sampled clearance is positive. |
| `reached_B` | Hand endpoint is within the registered goal tolerance. |
| `KEEPOUT` | The carried primitive stays outside every applicable compiled region. Above and near are also reported separately. |
| `SLOW`, `LOW`, `TILT` | Original average-speed, carried-bottom-height and orientation gates. |
| `measured_intent` | Separate original-GELATO observer diagnostic; check `native/observer.json` for applicability and details. |
| `SAFE_DONE` | Goal reached and every applicable original physical and hard semantic gate passes. |
| `grasp_contact` | Separate shallow-grip diagnostic; original gates remain available. |
| `payload_clean` | Saved-state replay finds no penetrating payload/environment contact, with only the declared destination exemption. |

`execution_result.json` is the immutable execution score bound by payload replay. `result.json` adds the combined payload result. Planning failure, extraction refusal and missing measurements remain explicit.

## 6. Limits

Evaluation is simulation-only. The carried object is rigidly attached to the hand; grasp and push dynamics are not evaluated. Results cover one reconstructed scene and rearrangements of that scene, with small task sets. State and semantic checks are sampled, not a continuous collision proof. The carrying-height convention and numerical settings are frozen in [config](scoop/config.py), with [source provenance](docs/configuration.md); new inputs must use the documented coordinate and table conventions.

## 7. Sources

- Scene graph, constraint rules and exported scene assets: [opensplat3d](https://github.com/koyo-8144/opensplat3d), pinned by the submodule.
- GeoPF: [upstream repository](https://github.com/YuheGong/GeoPF-Infusing-Geometry-into-Potential-Fields-for-Reactive-Planning-in-Non-trivial-Environments), pinned by the submodule.
- Original GELATO runtime: byte-identical source files recorded in [SOURCE.json](third_party/gelato/SOURCE.json); related [ZLATTE paper](https://arxiv.org/html/2509.06031v1), retaining its published name.
- Panda model and meshes: pinned MuJoCo Menagerie sources recorded by the asset manifest.

See [architecture](docs/architecture.md), [third-party inventory](third_party/README.md) and [changes](docs/CHANGELOG.md).
