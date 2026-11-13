I evaluated six frozen A1 tasks and preserved A0 as a separate zero-task attempt.

| Scene / run suffix | A1 tasks | P1: SCOOP / GELATO | P2: SCOOP / GELATO |
| --- | ---: | --- | --- |
| franka1 / d4fced30 | 0 | Not evaluated | Not evaluated |
| franka2 / d96382e8 | 0 | Not evaluated | Not evaluated |
| scan / f95c5eb9 | 6 | 5/6 / 2/6 | 5/6 / 2/6 |

I can conclude only about these six next-to tasks: one scene, three objects, no explicit keepout, and a poor or ambiguous fit in every task. Both franka reconstructions retain almost the original positions (median differences 6.8/13.1 mm); changed object sets/names cause their formal new-layout labels. Only the scan has a new placement.

For four SLOW tasks (C0000/2/4/9, including inherited constraints), SCOOP-ref passes 3/4; GELATO-rule and GeoPF pass 0/4. All three pass both non-SLOW tasks (C0007/11). Each P1/P2 comparison has two shared successes, three SCOOP-only and one shared failure. Raw hard extraction matches 6/6 references, with no refusals; native-format parsing is separate. I made 12 actual model attempts, without retry.

| Variant | Safe + payload | Preference | Both | Regressions | Correct SLOW-cap refusal |
| --- | ---: | ---: | ---: | ---: | ---: |
| H-D3 | 10/12 | 5/12 | 5/12 | 0 | 3 |
| H-D2 | 10/12 | 5/12 | 5/12 | 0 | 3 |
| H-primary | 10/12 | 1/12 | 1/12 | 0 | 3 |
| GELATO-pref | 4/12 | 6/12 | 4/12 | 6 | 0 |

I retain all 12 conditions per variant, including two unavailable SCOOP bases per hybrid and four speed-rule rejections for the comparator. Preference thresholds are 1.1× speed and 1 cm mean displacement toward base-frame −y. Direction-speed diagnostics are 5/5 within [0.95,1.05] for each hybrid and 0/3 for the comparator. H-D3/H-D2 have the same core counts here. [Diagnostic plot](A1/A1_direction_timing.png).

| P1 task | Method | Registered category | Raw first failure |
| --- | --- | --- | --- |
| C0000 | SCOOP-ref | Input quality | PLAN_INFEASIBLE |
| C0000 | GELATO-rule | Input quality | SLOW |
| C0002 | GELATO-rule | Input quality | TECHNICAL_ERROR |
| C0004 | GELATO-rule | Input quality | SLOW |
| C0009 | GELATO-rule | Input quality | TECHNICAL_ERROR |

I retain the registered input-quality category for every failure; it records association, not causation. GELATO's optimizer produces nonpositive speeds for C0002/9 under slow+low. The unchanged v0.1 repair covers only one local slower constraint: this is frozen behavior, not a new guard or environment fault. SCOOP's C0000 fails goal-orientation planning under TILT.

| Scene | Object | Input issue |
| --- | --- | --- |
| franka1 | 9 book | uncertain name |
| franka1 | 18 magazine | uncertain name; ambiguous fit; residual 28.64% |
| franka1 | 19 tuna can | uncertain name |
| franka1 | 23 power drill | poor fit; ambiguous fit; residual 70.83%; slides 7.9 mm/2 s |
| franka1 | 25 mustard bottle | poor fit; residual 35.18% |
| franka1 | 33 cereal box | slides 6.3 mm/2 s |
| franka2 | 21 cereal box | ambiguous fit; residual 20.33%; later robot-base contact |
| franka2 | 42 cereal box | ambiguous fit; residual 32.53% |
| franka2 | 49 power drill | poor fit; ambiguous fit; residual 67.01%; slides 14.1 mm/2 s; initial shift 15.0 mm |
| franka2 | 57 black can | later robot-base contact |
| scan | 90 banana | poor fit; ambiguous fit; residual 92.98%; initial shift 51.4 mm |
| scan | 105 mug | poor fit; ambiguous fit; residual 91.99%; initial shift 90.3 mm |
| scan | 107 power drill | poor fit; ambiguous fit; residual 92.21% |

I found no clean original 36-candidate grasp for 9/19 franka objects: book 9, tin cans 16/30, drills 23/49, mustard 25 and cereal boxes 21/33/58. The drills and cereal 33 keep sliding through 60 seconds. S2's conservative 30-second horizon inflates 33 by about 9.5 cm and 49 by 21 cm. I kept the inputs and thresholds unchanged. Could you improve the drill fitting or provide a version in which all objects settle?

I recorded >5 mm non-carried drift in 20 passing conditions (maximum 6.23 mm), retaining diagnostic labels and original gate results. Both franka smoke runs passed in A0; the scan passed in A1, with its earlier rejection retained. Smoke and old DEVELOPMENT cases are excluded from v8.

I froze A1 before methods and independently checked all 78 conditions, six excluded baseline prerequisites and 1,902 candidates. The original 78 tests passed; A1 had 77 passes and one prose scan finding, followed by five passing checks after a prose correction. Publication scans have zero findings.

I used branch `phase15-newscenes`, upstream `5da9893a8b46d0de290e17c4ea07ed5957d6716c`, CPU Python 3.12.6, NumPy 1.26.4, SciPy 1.14.1 and MuJoCo 3.12.0. After README installation:

```text
python -m scoop.assets
python examples/phase15_A1/reproduce.py --inputs <saved-5da9893-checkout> --output <new-directory>
```

I have not executed that fresh construction recipe; it makes no method/model request. A0 requires its archived implementation (commit 3a5dfad). [Executed audit sources](A1/analysis_sources/README.md) and [full rows](A1/A1_unit_results.md) are available.

I completed the numerical work and independent recount; minimum-duration observation and final acceptance remain pending until at least 10:47:46 UTC.
