# Results and provenance

These are archived evaluations from the original repository, not new experimental outcomes for this refactor. The source working tree was frozen at the commits below. Numerical regression and fresh-clone evidence for the new package are recorded separately at release time.

| Evaluation | SCOOP | Comparator | Definition |
| --- | ---: | ---: | --- |
| Held-out reference-constraint tasks | 22/26 | GeoPF → GELATO 1/26 | Original SAFE_DONE; matched reference constraints. |
| Hard-language extraction | 30/30 | Frozen rule grammar 20/30 | Exact canonical answer, including six refusal instructions. |
| End-to-end feasible language tasks | 8/15 | Native GELATO parsing 3/15 | Original physical and reference semantic gates. |

For the held-out tasks, adding the payload replay gate gives SCOOP 21/26 and GeoPF → GELATO 0/26. For the end-to-end tasks, the payload gate preserves the 8/15 and 3/15 counts. The end-to-end cohort has 15 frozen feasible tasks from 24 intended executable instructions; the other nine have no accepted layout. Do not present it as 24 executed tasks.

The release regression for the rule grammar asks whether all thirty outputs reproduce the frozen rule outputs; it does not mean that the rule grammar answers all thirty correctly. Cached language extraction reproduces the thirty frozen language answers and records the exact template hash.

The archived SCOOP language table reuses eleven reference-native executions when compiled inputs match. The native GELATO table contains fourteen executed runs. The release regression suite separately plans and executes three fixed tasks afresh; it does not rerun the entire historical cohorts.

## Source bindings

Original repository: [JIMMY081105/3DGS-scene-graph-and-Gelato](https://github.com/JIMMY081105/3DGS-scene-graph-and-Gelato).

The following artifact names and hashes identify the archived evaluation tables. They are external evaluation artifacts produced by the named source branches; they are not claimed to be files tracked by those commits.

| Archived artifact | Source branch | Source code commit | Artifact SHA256 |
| --- | --- | --- | --- |
| `funnel_v6.json` | `phase11-m8` | `c2aa80022aeb3d81ab285d37fb144a438e01a0a8` | `737ad393cc96321b3f1491b865c257b3f86481dda2e50a41a5c8f9df7fd632d1` |
| `results_M8-LM.json` | `phase13-semantic24` | `c673dda59ddb93a11cda82b40304c790ed747987` | `af00aa4848042bb2fcdc9d2d58712ebd14f12f7e8b7839bd3f580be61615c794` |
| `results_G-LM.json` | `phase13-semantic24` | `c673dda59ddb93a11cda82b40304c790ed747987` | `0b7c621ed0f6190d88a71d6909dc9d03c159d92c90640c5bcc7a7e9fe92306c9` |
| `extraction_LM.json` | `phase13-semantic24` | `c673dda59ddb93a11cda82b40304c790ed747987` | `955940aab78652914f903073baea03084387f0c48f930c15705e0acd43a78a58` |
| `extraction_rule_v3.json` | `phase13-semantic24` | `c673dda59ddb93a11cda82b40304c790ed747987` | `c2b7097dc52cd04324b2109080a44ef45eb1c8390aff392631980e8786fdcd56` |

## Name mapping

| Original internal name | Public name |
| --- | --- |
| M8, U3 joint engine | SCOOP joint planner |
| M8-ref | SCOOP with reference hard constraints |
| M8-LM | SCOOP with the language frontend |
| M8-rule | SCOOP with the frozen rule grammar |
| M1-ref | gelato-rule |
| G-LM | gelato-native |
| M0-ref | geopf |
| S4 | Separate shallow-grip contact diagnostic |

All counts are simulation results. The attachment is kinematic, task sets are small, geometry comes from one reconstructed scene and its rearrangements, and sampled gates do not establish continuous collision freedom or real grasp success.


## New cached preference comparison

This is a new, outcome-reporting experiment on eight previously successful initialized tasks, each with authored cached “a bit faster” and “a bit to the left” preferences. It is separate from the archived evaluations above. Eight SCOOP bases and eight common GeoPF initial paths were newly generated, followed by sixteen native executions per method. Initialized geometry, attachment and the previously measured task baseline-speed input are fixed inputs; the planned paths and executed trajectories are new. There are no live language-model calls and this does not measure extraction accuracy.

The primary protocol was recorded before the hybrid experiments. It keeps the original state predicate, controllers, SAFE_DONE and payload gates. Original GELATO receives rule-mapped hard records plus the preference and uses the common fresh GeoPF initial path. The hybrid gives GELATO soft records only, then checks a descending joint/clock mixture. No failure is omitted. Preference achievement is a report, not a release pass condition.

Faster requires executed average speed >=1.1 times the new SCOOP execution. Left requires mean lateral displacement >=0.01 m towards -y. Both actual execution timelines are normalized to 1001 physical-time samples. Tables show signed mean delta y: negative means left. Speed and left criteria are applied to unrounded values. Correct refusal means SLOW + faster + alpha zero and is reported separately from preference achievement.

| Primary method | SAFE_DONE | SAFE_DONE + payload | Requested preference | Faster | Left | Safe and preference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SCOOP + GELATO soft preferences | 16/16 | 16/16 | 0/16 | 0/8 | 0/8 | 0/16 |
| Original GELATO, hard rules + preferences | 6/16 | 6/16 | 15/16 | 8/8 | 7/8 | 5/16 |

Primary alpha counts: 1: 0, 0.75: 1, 0.5: 3, 0.25: 1, 0: 11. Correct refusals: 1. Safety preservation does not demonstrate useful preference adaptation on this small sample.

| Case | Preference | SLOW | Alpha | SAFE_DONE + payload | Speed ratio | Mean delta y (m) | Requested preference | Correct refusal | Larger-alpha rejection / proposal failure |
| --- | --- | --- | ---: | --- | ---: | ---: | --- | --- | --- |
| I01 | faster | no | 0.75 | yes | 1.092210970 | -0.000009366 | no | no | 1: HARD_SPEED(segment) |
| I01 | left | no | 0 | yes | 1.000000000 | 0.000000000 | no | no | Proposal: ValueError: Soft proposal pose IK failed the existing task construction tolerances |
| I04 | faster | yes | 0 | yes | 1.000000000 | 0.000000000 | no | yes | 1: HARD_SPEED(joint); 0.75: HARD_SPEED(joint); 0.5: HARD_SPEED(joint); 0.25: HARD_SPEED(joint) |
| I04 | left | yes | 0 | yes | 1.000000000 | 0.000000000 | no | no | 1: HARD_SPEED(joint+segment); 0.75: HARD_SPEED(joint+segment); 0.5: HARD_SPEED(joint+segment); 0.25: HARD_SPEED(joint+segment) |
| I07 | faster | yes | 0.25 | yes | 1.046463819 | -0.000165938 | no | no | 1: HARD_SPEED(segment); 0.75: HARD_SPEED(segment); 0.5: HARD_SPEED(segment) |
| I07 | left | yes | 0 | yes | 1.000000000 | 0.000000000 | no | no | Proposal: ValueError: Soft proposal pose IK failed the existing task construction tolerances |
| I08 | faster | no | 0 | yes | 1.000000000 | 0.000000000 | no | no | 1: HARD_SPEED(joint); 0.75: HARD_SPEED(joint); 0.5: HARD_SPEED(joint); 0.25: HARD_SPEED(joint) |
| I08 | left | no | 0 | yes | 1.000000000 | 0.000000000 | no | no | 1: HARD_SPEED(joint+segment); 0.75: HARD_SPEED(joint+segment); 0.5: HARD_SPEED(joint+segment); 0.25: HARD_SPEED(joint+segment) |
| I09 | faster | yes | 0.5 | yes | 1.082256405 | -0.000128104 | no | no | 1: HARD_SPEED(segment); 0.75: HARD_SPEED(segment) |
| I09 | left | yes | 0 | yes | 1.000000000 | 0.000000000 | no | no | 1: HARD_SPEED(joint+segment); 0.75: HARD_SPEED(segment); 0.5: HARD_SPEED(segment); 0.25: HARD_SPEED(segment) |
| I19 | faster | yes | 0.5 | yes | 1.071220845 | -0.000216603 | no | no | 1: HARD_SPEED(segment); 0.75: HARD_SPEED(segment) |
| I19 | left | yes | 0 | yes | 1.000000000 | 0.000000000 | no | no | 1: HARD_SPEED(segment); 0.75: HARD_SPEED(segment); 0.5: HARD_SPEED(segment); 0.25: HARD_SPEED(segment) |
| I20 | faster | no | 0.5 | yes | 1.084659753 | -0.000172222 | no | no | 1: HARD_SPEED(segment); 0.75: HARD_SPEED(segment) |
| I20 | left | no | 0 | yes | 1.000000000 | 0.000000000 | no | no | Proposal: ValueError: Soft proposal pose IK failed the existing task construction tolerances |
| I21 | faster | no | 0 | yes | 1.000000000 | 0.000000000 | no | no | 1: HARD_SPEED(joint); 0.75: HARD_SPEED(joint); 0.5: HARD_SPEED(joint); 0.25: HARD_SPEED(joint) |
| I21 | left | no | 0 | yes | 1.000000000 | 0.000000000 | no | no | 1: HARD_SPEED(joint+segment); 0.75: HARD_SPEED(joint+segment); 0.5: HARD_SPEED(joint+segment); 0.25: HARD_SPEED(joint+segment) |

### Bounded IK failures in the primary experiment

Waypoint indices below are zero-based out of forty. Existing tolerances remain position <=0.005 m and orientation <=0.03 rad, with a maximum of 160 solver evaluations per waypoint. The three rejected proposals exceeded the orientation tolerance. No tolerance was relaxed.

| Case | Preference | Failed waypoint | Position error (m) | Orientation error (rad) | Evaluations |
| --- | --- | ---: | ---: | ---: | ---: |
| I01 | left | 6 | 0.000161067910367 | 0.0350117155022 | 160 |
| I07 | left | 31 | 0.000213020123933 | 0.0315201949303 | 160 |
| I20 | left | 7 | 0.000290684019655 | 0.0452099359346 | 160 |


### POST-HOC conditional speed-veto diagnostic

This diagnostic was specified after seeing the primary observations and started only after all primary comparisons finished. It is excluded from preregistered conclusions. Its only policy change makes the internal hand/body segment-speed cap applicable only when the original task has SLOW. The original joint-speed cap, state checks, alpha order, IK tolerances, executor and all execution/payload gates remain unchanged. This policy lives in an isolated external diagnostic harness; the shipped hybrid retains the primary policy.

The actual original hard specs and executed semantic applicability identify SLOW on I04, I07, I09 and I19, each with speed scale 0.5. I07 inherits a graph constraint. I01, I08, I20 and I21 have scale 1. The diagnostic instruction's narrative that only I04 was SLOW conflicts with these saved inputs; the diagnostic therefore preserves the cap on all four actual SLOW tasks. No original spec or result was changed.

All sixteen Cartesian proposal outputs were generated again and compared with the primary arrays bit for bit, along with converted joint proposals where IK succeeded; IK audits match exactly. Every SLOW reference is unchanged, and all sixteen diagnostic native executions are fresh. No further parameter adjustment follows the diagnostic outcome.

| POST-HOC diagnostic | SAFE_DONE | SAFE_DONE + payload | Requested preference | Faster | Left | Safe and preference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Conditional hand/body speed veto | 16/16 | 16/16 | 2/16 | 2/8 | 0/8 | 2/16 |

POST-HOC alpha counts: 1: 2, 0.75: 0, 0.5: 2, 0.25: 1, 0: 11. Correct refusals: 1. These observations do not replace or improve the original primary counts.

| Case | Preference | SLOW | Alpha | SAFE_DONE + payload | Speed ratio | Mean delta y (m) | Requested preference | Correct refusal | Larger-alpha rejection / proposal failure |
| --- | --- | --- | ---: | --- | ---: | ---: | --- | --- | --- |
| I01 | faster | no | 1 | yes | 1.125790531 | -0.000013115 | yes | no | none |
| I01 | left | no | 0 | yes | 1.000000000 | 0.000000000 | no | no | Proposal: ValueError: Soft proposal pose IK failed the existing task construction tolerances |
| I04 | faster | yes | 0 | yes | 1.000000000 | 0.000000000 | no | yes | 1: HARD_SPEED(joint); 0.75: HARD_SPEED(joint); 0.5: HARD_SPEED(joint); 0.25: HARD_SPEED(joint) |
| I04 | left | yes | 0 | yes | 1.000000000 | 0.000000000 | no | no | 1: HARD_SPEED(joint+segment); 0.75: HARD_SPEED(joint+segment); 0.5: HARD_SPEED(joint+segment); 0.25: HARD_SPEED(joint+segment) |
| I07 | faster | yes | 0.25 | yes | 1.046463819 | -0.000165938 | no | no | 1: HARD_SPEED(segment); 0.75: HARD_SPEED(segment); 0.5: HARD_SPEED(segment) |
| I07 | left | yes | 0 | yes | 1.000000000 | 0.000000000 | no | no | Proposal: ValueError: Soft proposal pose IK failed the existing task construction tolerances |
| I08 | faster | no | 0 | yes | 1.000000000 | 0.000000000 | no | no | 1: HARD_SPEED(joint); 0.75: HARD_SPEED(joint); 0.5: HARD_SPEED(joint); 0.25: HARD_SPEED(joint) |
| I08 | left | no | 0 | yes | 1.000000000 | 0.000000000 | no | no | 1: HARD_SPEED(joint+segment); 0.75: HARD_SPEED(joint+segment); 0.5: HARD_SPEED(joint+segment); 0.25: HARD_SPEED(joint+segment) |
| I09 | faster | yes | 0.5 | yes | 1.082256405 | -0.000128104 | no | no | 1: HARD_SPEED(segment); 0.75: HARD_SPEED(segment) |
| I09 | left | yes | 0 | yes | 1.000000000 | 0.000000000 | no | no | 1: HARD_SPEED(joint+segment); 0.75: HARD_SPEED(segment); 0.5: HARD_SPEED(segment); 0.25: HARD_SPEED(segment) |
| I19 | faster | yes | 0.5 | yes | 1.071220845 | -0.000216603 | no | no | 1: HARD_SPEED(segment); 0.75: HARD_SPEED(segment) |
| I19 | left | yes | 0 | yes | 1.000000000 | 0.000000000 | no | no | 1: HARD_SPEED(segment); 0.75: HARD_SPEED(segment); 0.5: HARD_SPEED(segment); 0.25: HARD_SPEED(segment) |
| I20 | faster | no | 1 | yes | 1.185181072 | -0.000374750 | yes | no | none |
| I20 | left | no | 0 | yes | 1.000000000 | 0.000000000 | no | no | Proposal: ValueError: Soft proposal pose IK failed the existing task construction tolerances |
| I21 | faster | no | 0 | yes | 1.000000000 | 0.000000000 | no | no | 1: HARD_SPEED(joint); 0.75: HARD_SPEED(joint); 0.5: HARD_SPEED(joint); 0.25: HARD_SPEED(joint) |
| I21 | left | no | 0 | yes | 1.000000000 | 0.000000000 | no | no | 1: HARD_SPEED(joint+segment); 0.75: HARD_SPEED(joint+segment); 0.5: HARD_SPEED(joint+segment); 0.25: HARD_SPEED(joint+segment) |

### New experiment bindings and scope

| Evidence | Binding |
| --- | --- |
| Scientific code commit | `61a99282c0f4b6aa33b92a62bb3ddac798f82706` |
| Runtime and input source fingerprint | `c61433ffcd7709249164ef50d4a2910e4c87b2c220d67000c03b93c115f93e06` |
| Original primary protocol SHA256 | `42471dd8e4059d04d970d068f86a5110351bdb95c0f2b544e9a476d2dc59a4d7` |
| Primary summary SHA256 | `84246b17f6c30397b7cf5817635570f8ee806b08ac814520e91c55968f6773d0` |
| Independent primary check SHA256 | `894fd3b2ef52dc47990eb617747c3b39f318170cd2a0c06e10299c8e24df1956` |
| POST-HOC protocol SHA256 | `851667c8ea0f8ba09c9e0ff1c4c007befa5bdf572d36170a49d2f6dc5de1c752` |
| POST-HOC summary SHA256 | `256153c85b9c61e9e03ea705e9006ae7b757495604ce72df6d34ed26ed6a2850` |
| Independent POST-HOC check SHA256 | `3dbe4613c6033ec9afe2d4be1ccb9a59e71bb6d38c93b94db4f6cd1b5ff84611` |

These checks bind all primary receipts, native witnesses, actual-execution metrics, common initial paths and accepted hybrid references. The independent verifier recomputes preference metrics and rechecks accepted references with the original state predicate; it checks saved execution gate flags for consistency rather than claiming a new full contact replay. Raw campaign artifacts remain external release evidence, identified by the hashes above. They are not added to the runtime dependency graph.

A separate fresh scene-construction smoke used a copied registered graph, newly assembled scene and no supplied initialized task: status `TASK_INFEASIBLE`, native execution `no`, SAFE_DONE `no`. It uses the same registered assets and is not an unseen-scene generalization test.

That original I01 instruction retained an inactive explicit keepout region and was declined by the preserved registered layout filter, not executed. An additional simple instruction, “Move the green can next to the magazine.”, was then tested separately on another fresh assembly: status `EXECUTED`, native execution `yes`, SAFE_DONE plus payload `yes`. The original refusal remains in the evidence; no layout filter or hard threshold changed. This exercises construction through execution on registered assets only.

The additional simple case has observer status `NOT_APPLICABLE` because no GELATO motion constraints require observation; its stored measured-intent boolean is therefore false. This separate observer diagnostic is outside the preserved original SAFE_DONE definition. It is not a failed spatial-relation assessment for this case.

The task selection conditions on earlier SCOOP success. There is one reconstructed scene, small task counts, rigid attachment, cached authored preferences and sampled safety checks. No population improvement, new-scene robustness or physical grasp success follows from these results.


## DEVELOPMENT / POST-HOC shape and SCOOP clock

This is outcome-informed development on the same already inspected cases. It is excluded from every preregistered conclusion. It provides no independent evidence for new scenes or tasks. Published main and both release tags remain unchanged; no new tag is issued.

The new optional API and exact timing definition are documented in [development](DEVELOPMENT.md). The only changed algorithm stage accepts position IK at the original tolerance while treating orientation as a soft objective, then uses SCOOP retiming for every alpha. Original contact, tilt, joint, execution and payload gates remain fixed. Every waypoint orientation error is retained, including errors above the former IK orientation acceptance threshold. Those errors are independently verified against the original successful IK audits or newly recomputed for the three formerly rejected proposals.

| Development observations | Completed | SAFE_DONE | SAFE_DONE + payload | Preference | Faster | Left | Safe and preference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H-D2 | 16/16 | 15/16 | 15/16 | 8/16 | 2/8 | 6/8 | 7/16 |

The following rows compare the same units across the primary method and both post-hoc variants. Negative delta y is left. All criteria use unrounded actual native execution metrics. The lateral metric uses normalized physical time, so it can reflect both geometry and timing; it is not a pure geometry-only displacement claim. Alpha zero in H-D2 is a geometry fallback with a regenerated clock; its SLOW/faster marker is counted as correct refusal only when the actual speed criterion is unmet. Target-speed clipping by applicable SLOW remains visible in each unit's metadata. This reporting distinction does not change any preference threshold or original count.

| Case | Method | Alpha | Rejection / proposal failure | Speed ratio | Mean delta y (m) | Preference met | Correct refusal | SAFE_DONE + payload |
| --- | --- | ---: | --- | ---: | ---: | --- | --- | --- |
| I01 faster | Primary | 0.75 | 1:HARD_SPEED | 1.092210970 | -0.000009366 | False | False | True |
| I01 faster | H-D1 | 1 | none | 1.125790531 | -0.000013115 | True | False | True |
| I01 faster | H-D2 | 1 | none | 1.125670989 | -0.000000887 | True | False | True |
| I01 left | Primary | 0 | ValueError: Soft proposal pose IK failed the existing task construction tolerances | 1.000000000 | 0.000000000 | False | False | True |
| I01 left | H-D1 | 0 | ValueError: Soft proposal pose IK failed the existing task construction tolerances | 1.000000000 | 0.000000000 | False | False | True |
| I01 left | H-D2 | 1 | none | 0.910876845 | -0.010938876 | True | False | True |
| I04 faster | Primary | 0 | 1:HARD_SPEED; 0.75:HARD_SPEED; 0.5:HARD_SPEED; 0.25:HARD_SPEED | 1.000000000 | 0.000000000 | False | True | True |
| I04 faster | H-D1 | 0 | 1:HARD_SPEED; 0.75:HARD_SPEED; 0.5:HARD_SPEED; 0.25:HARD_SPEED | 1.000000000 | 0.000000000 | False | True | True |
| I04 faster | H-D2 | 1 | none | 0.999999603 | -0.000000062 | False | False | True |
| I04 left | Primary | 0 | 1:HARD_SPEED; 0.75:HARD_SPEED; 0.5:HARD_SPEED; 0.25:HARD_SPEED | 1.000000000 | 0.000000000 | False | False | True |
| I04 left | H-D1 | 0 | 1:HARD_SPEED; 0.75:HARD_SPEED; 0.5:HARD_SPEED; 0.25:HARD_SPEED | 1.000000000 | 0.000000000 | False | False | True |
| I04 left | H-D2 | 1 | none | 1.073464889 | -0.013135118 | True | False | True |
| I07 faster | Primary | 0.25 | 1:HARD_SPEED; 0.75:HARD_SPEED; 0.5:HARD_SPEED | 1.046463819 | -0.000165938 | False | False | True |
| I07 faster | H-D1 | 0.25 | 1:HARD_SPEED; 0.75:HARD_SPEED; 0.5:HARD_SPEED | 1.046463819 | -0.000165938 | False | False | True |
| I07 faster | H-D2 | 1 | none | 1.000480152 | -0.000030370 | False | False | True |
| I07 left | Primary | 0 | ValueError: Soft proposal pose IK failed the existing task construction tolerances | 1.000000000 | 0.000000000 | False | False | True |
| I07 left | H-D1 | 0 | ValueError: Soft proposal pose IK failed the existing task construction tolerances | 1.000000000 | 0.000000000 | False | False | True |
| I07 left | H-D2 | 1 | none | 0.996325834 | -0.022633335 | True | False | True |
| I08 faster | Primary | 0 | 1:HARD_SPEED; 0.75:HARD_SPEED; 0.5:HARD_SPEED; 0.25:HARD_SPEED | 1.000000000 | 0.000000000 | False | False | True |
| I08 faster | H-D1 | 0 | 1:HARD_SPEED; 0.75:HARD_SPEED; 0.5:HARD_SPEED; 0.25:HARD_SPEED | 1.000000000 | 0.000000000 | False | False | True |
| I08 faster | H-D2 | 1 | none | 0.999998546 | 0.000000683 | False | False | True |
| I08 left | Primary | 0 | 1:HARD_SPEED; 0.75:HARD_SPEED; 0.5:HARD_SPEED; 0.25:HARD_SPEED | 1.000000000 | 0.000000000 | False | False | True |
| I08 left | H-D1 | 0 | 1:HARD_SPEED; 0.75:HARD_SPEED; 0.5:HARD_SPEED; 0.25:HARD_SPEED | 1.000000000 | 0.000000000 | False | False | True |
| I08 left | H-D2 | 1 | native: GOAL_NOT_REACHED,TRACKING | 0.879805114 | -0.025190210 | True | False | False |
| I09 faster | Primary | 0.5 | 1:HARD_SPEED; 0.75:HARD_SPEED | 1.082256405 | -0.000128104 | False | False | True |
| I09 faster | H-D1 | 0.5 | 1:HARD_SPEED; 0.75:HARD_SPEED | 1.082256405 | -0.000128104 | False | False | True |
| I09 faster | H-D2 | 1 | none | 1.000009112 | -0.000001883 | False | False | True |
| I09 left | Primary | 0 | 1:HARD_SPEED; 0.75:HARD_SPEED; 0.5:HARD_SPEED; 0.25:HARD_SPEED | 1.000000000 | 0.000000000 | False | False | True |
| I09 left | H-D1 | 0 | 1:HARD_SPEED; 0.75:HARD_SPEED; 0.5:HARD_SPEED; 0.25:HARD_SPEED | 1.000000000 | 0.000000000 | False | False | True |
| I09 left | H-D2 | 1 | none | 1.001046241 | -0.008641949 | False | False | True |
| I19 faster | Primary | 0.5 | 1:HARD_SPEED; 0.75:HARD_SPEED | 1.071220845 | -0.000216603 | False | False | True |
| I19 faster | H-D1 | 0.5 | 1:HARD_SPEED; 0.75:HARD_SPEED | 1.071220845 | -0.000216603 | False | False | True |
| I19 faster | H-D2 | 1 | none | 1.000004866 | -0.000000446 | False | False | True |
| I19 left | Primary | 0 | 1:HARD_SPEED; 0.75:HARD_SPEED; 0.5:HARD_SPEED; 0.25:HARD_SPEED | 1.000000000 | 0.000000000 | False | False | True |
| I19 left | H-D1 | 0 | 1:HARD_SPEED; 0.75:HARD_SPEED; 0.5:HARD_SPEED; 0.25:HARD_SPEED | 1.000000000 | 0.000000000 | False | False | True |
| I19 left | H-D2 | 1 | none | 0.999014641 | -0.007685726 | False | False | True |
| I20 faster | Primary | 0.5 | 1:HARD_SPEED; 0.75:HARD_SPEED | 1.084659753 | -0.000172222 | False | False | True |
| I20 faster | H-D1 | 1 | none | 1.185181072 | -0.000374750 | True | False | True |
| I20 faster | H-D2 | 1 | none | 1.187461954 | -0.000073832 | True | False | True |
| I20 left | Primary | 0 | ValueError: Soft proposal pose IK failed the existing task construction tolerances | 1.000000000 | 0.000000000 | False | False | True |
| I20 left | H-D1 | 0 | ValueError: Soft proposal pose IK failed the existing task construction tolerances | 1.000000000 | 0.000000000 | False | False | True |
| I20 left | H-D2 | 1 | none | 0.992356587 | -0.035171042 | True | False | True |
| I21 faster | Primary | 0 | 1:HARD_SPEED; 0.75:HARD_SPEED; 0.5:HARD_SPEED; 0.25:HARD_SPEED | 1.000000000 | 0.000000000 | False | False | True |
| I21 faster | H-D1 | 0 | 1:HARD_SPEED; 0.75:HARD_SPEED; 0.5:HARD_SPEED; 0.25:HARD_SPEED | 1.000000000 | 0.000000000 | False | False | True |
| I21 faster | H-D2 | 1 | none | 0.999999758 | 0.000000068 | False | False | True |
| I21 left | Primary | 0 | 1:HARD_SPEED; 0.75:HARD_SPEED; 0.5:HARD_SPEED; 0.25:HARD_SPEED | 1.000000000 | 0.000000000 | False | False | True |
| I21 left | H-D1 | 0 | 1:HARD_SPEED; 0.75:HARD_SPEED; 0.5:HARD_SPEED; 0.25:HARD_SPEED | 1.000000000 | 0.000000000 | False | False | True |
| I21 left | H-D2 | 1 | none | 1.609596518 | -0.016426481 | True | False | True |

Code frozen before cases: `aee9da8c965d810fca9d0624f326d2139ce8c1d2`; source fingerprint `5aeec52e23d0bb1e90af18f85e7115d4259231a265d4201059887bbe368b3365`; protocol SHA256 `a2b9c5cecd5154eeab9821fcd40a58f5684368c986eedb9cc137b23ed01bd3ee`; summary SHA256 `a4d93bc86b0604bed7b19e0f11a9bb566d98ebe5030e9bf5b6c52d98465fbe2b`; independent verification SHA256 `de4c68b0e976e557223e251e2418a2c2c1979e8e9e0f6aa2070b19af7e19c808`. The check covers 640 waypoint-error records, reconstructed SCOOP clocks, all alpha decisions, actual execution metrics and preserved primary/H-D1 witness hashes. It does not claim a new complete native contact replay. No setting was tuned after observing these development outcomes.


## S6 known issues and constraint-limited requests

H-D2 is frozen at its existing code and native outcomes. No further iteration or native execution was performed for this explanatory review. These are DEVELOPMENT / POST-HOC observations on already seen tasks; independent new scenes and tasks are the next evaluation step before considering a release.

### Unrequested speed change in I21-left

The instruction requested only a leftward change, but actual average speed became 1.609596518 times the SCOOP execution. S5 applies the overall GELATO ratio r even to direction preferences, coupling shape and speed. A later design should apply r only for speed preferences; that change was not implemented here.

The recorded r is 1.004905227337, not 1.61. At the same saved joint geometry, a static calculation replacing r by 1 changes the reference duration from 3.174779682509s to 3.180422806950s: a reference-speed factor of 1.001777485371. Therefore r alone does not explain the full actual 1.61 factor. Changed geometry, its joint-limited timing, and retiming from the configured base speed also contribute. The saved reference path length changes from 0.030539664772m to 0.067249221584m, and duration from 2.316256769118s to 3.174779682509s. The r=1 calculation is a clock-only audit of the saved path, not a new native counterfactual execution or an estimate of its actual performance.

### Native failure in I08-left

The planned state checks passed, but the native execution failed tracking and did not reach the endpoint. RMS tracking error was 0.015046250516490452m; final goal error was 0.0463289935481323m. The case remains in all denominators. The preference count includes it, which is why preference 8/16 differs from jointly safe/payload/preference 7/16. No rerun, tolerance change or case exclusion was made.

### Faster requests limited by hard constraints

I04, I07, I09 and I19 have applicable SLOW constraints. Their requested target speeds were clipped to the original configured SLOW cap and actual speed ratios stayed approximately 1.0. This is successful hard-constraint enforcement, or correct refusal of the faster request, even though alpha=1. Alpha reports accepted shape, not whether the requested speed was accepted. I04 also has a binding joint cap.

The frozen original alpha-zero-based correct-refusal marker remains 0; the S6 explanatory interpretation separately identifies these four SLOW-limited requests. It does not rewrite any prior unit, summary, comparison, preregistration or verification report.

| Faster unit | Actual speed ratio | SLOW target clipped | Joint-cap binding segments | S6 interpretation |
| --- | ---: | --- | ---: | --- |
| I04 | 0.999999603 | True | 51/51 | SLOW correct refusal; joint cap also binds |
| I07 | 1.000480152 | True | 0/177 | SLOW correct refusal |
| I08 | 0.999998546 | False | 80/80 | Joint-cap-limited faster request |
| I09 | 1.000009112 | True | 0/121 | SLOW correct refusal |
| I19 | 1.000004866 | True | 0/137 | SLOW correct refusal |
| I21 | 0.999999758 | False | 41/41 | Joint-cap-limited faster request |

For I08 and I21 faster, every saved reference segment is bounded by the original 0.35rad/s joint limit. Their unchanged average speed is therefore consistent with a binding joint cap, not an applicable SLOW cap.

The read-only explanatory audit verifies the saved retiming expression, cap clipping, unchanged bindings and actual speed ratios against the independent native-evidence check. Audit SHA256: `33feeca9b1acb195a6e7650a15cf683adf90799dc27a7bf88376cb5929b1b92e`. It performs zero new native executions and does not turn development observations into preregistered evidence.


## S7 clarification of the I21-left speed side effect

S7 accepts the saved-path audit and corrects the earlier S6 causal shorthand. The main cause of the observed speed increase is geometry-dependent retiming, not the small GELATO ratio r.

After the leftward geometry change, saved reference path length grows from 0.030539664772m to 0.067249221584m (2.202029 times). Reference duration grows only from 2.316256769118s to 3.174779682509s (1.370651 times). The reference path-length/duration ratio therefore increases by 1.606556876; the independently measured actual native speed ratio is 1.609596518.

SCOOP retimes the changed geometry at the configured base-speed target, subject to the original joint cap, rather than preserving the original execution's average speed or duration. The longer path and geometry-dependent joint timing therefore produce a higher average speed. Recorded r is 1.004905227337, and changing only r to 1 at fixed saved geometry changes reference speed by just 1.001777485371. It contributes only a small part of this effect. Reference-clock calculations are distinguished from actual native measurements and do not constitute another native counterfactual execution.

A future direction-preference design should explicitly preserve the original average speed or duration according to a declared policy; r should apply only to speed preferences. To avoid an unrequested average-speed increase on a longer path, preserving average speed requires a correspondingly longer duration. This is a proposed correction to the S5 design, not an implemented or validated change.

Only explanatory text changed. There was no code change, rerun, threshold or count change. I08-left's native failure, the original comparison table, the separate S6 four SLOW refusals, and all primary/H-D1/H-D2 counts remain unchanged. Results remain DEVELOPMENT / POST-HOC on previously seen cases. New scenes and tasks are required for independent evaluation before release consideration.

Source for these values: the completed S6 explanatory audit, SHA256 `33feeca9b1acb195a6e7650a15cf683adf90799dc27a7bf88376cb5929b1b92e`. The original frozen code commit, raw native evidence and all previously published verification reports are preserved.
