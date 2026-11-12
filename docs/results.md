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
