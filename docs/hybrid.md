# Experimental hybrid

The hybrid starts with SCOOP's hard-constrained joint path. Original GELATO edits only the requested soft preferences. A bounded pose-IK conversion produces a joint proposal. The method mixes that proposal with the original reference and selects the largest safe alpha from `1, 0.75, 0.5, 0.25, 0`.

The experimental implementation retains the hard-gate regressions and complete cached example. The primary comparison and separate POST-HOC diagnostic, including unsuccessful preference outcomes, are reported in [results](results.md). The base `v0.1` tag remains fixed. Release tags require a fresh-clone test.

## Run a cached example

After installing and preparing assets as described in the README:

```powershell
.\.venv\Scripts\python.exe examples/run_hybrid.py
```

This uses the same initialized example and cached hard answer as the base example, plus an explicitly authored cached answer for “a bit faster”. It makes no model request. An authored preference fixture demonstrates the interface; it does not measure language-model accuracy.

For your own task, add these options to a `scoop run --method hybrid` command:

```powershell
--preference "a bit faster" --preference-cache examples/faster.json
```

Omit `--preference-cache` to use the configured interchangeable JSON client. The hard instruction remains in `--instruction`. The same preference options can be used with `gelato-rule` or `gelato-native`; those comparison methods run the original GELATO pipeline without the hybrid's hard-check backtracking.

Without `--preference`, the default hybrid language request uses the copied hard-task schema plus a `preferences` field. The original hard schema, extractor and prompt are retained for the base methods. Exact cached replay of the original hard extractor does not establish accuracy of the new combined language request.

## Preference data

```json
{
  "preferences": [
    {"kind": "speed", "sign": 1, "magnitude": "a_bit"},
    {"kind": "direction", "sign": -1, "magnitude": "a_bit", "target": "right"}
  ]
}
```

`kind` is `speed`, `direction` or `distance`; `sign` is `-1` or `1`; `magnitude` is `a_bit`, `default` or `much`. They map to original GELATO weights 1, 2 and 3. A speed target is optional. A distance target must be an exact scene object name.

For direction, `target` names one positive robot-base axis: `forward`, `right` or `up`, corresponding to +x, +y or +z. A negative sign reverses that axis. Thus “left” is `sign=-1, target="right"`, which means −y. The convention is independent of the camera view. A direction needs its axis target even though the target field is optional for other preference kinds.

Hard keepout, slow, low, tilt, carried-object and destination fields are rejected as preference fields. Existing scene constraints remain hard. The checker sees them even when GELATO receives no hard records.

## Acceptance and evidence

The original SCOOP state predicate checks native contacts, the attached payload, regions, height, tilt and joint limits. Mixed paths are sampled with a maximum joint step of 0.02 rad. Hand/body segment speeds are checked against the measured baseline times the task's speed scale, and joint speeds against the existing planner cap. Initial and goal joints remain fixed. These are sampled checks, not a continuous collision proof.

GELATO's positive finite speed output supplies the proposed clock. Each alpha mixes joint values and timestamps at the original path indices. Invalid proposals remain explicit, and the algorithm tries the unchanged base at alpha zero. At zero, the selected reference arrays retain their original dtype, shape and bytes. An empty preference list also retains the base without deformation.

`hybrid.json` records the base check, each attempted alpha, rejection reasons and the selected reference hash. `soft_request.json` records exactly the soft records sent to GELATO. `soft_gelato.npz` preserves raw original-GELATO output; `soft_ik.json` reports waypoint conversion errors. The accepted path then uses the original native controller and the original execution, semantic and payload gates. A successful planning check alone is insufficient to claim `SAFE_DONE`.

Preference reporting uses actual native executions. “Faster” requires executed average speed at least 1.1 times the freshly executed SCOOP base. “Left” requires mean displacement of at least 0.01 m in −y after normalizing both actual execution timelines to equal progress samples. Hard safety and preference attainment are reported separately; preference failure does not change a hard gate or trigger parameter tuning.

The preregistered small comparison uses the original successful task selection with newly generated paths and executions. It does not establish performance on an unseen scene, physical grasping or a broader task distribution.

The results page also records an external POST-HOC diagnostic that conditionally applies the hand/body segment cap only to actual SLOW tasks. That diagnostic changes no installed default, state predicate, joint cap, executor or scoring gate. It is excluded from the preregistered comparison.
