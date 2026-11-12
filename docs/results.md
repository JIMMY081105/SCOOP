# Frozen results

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
