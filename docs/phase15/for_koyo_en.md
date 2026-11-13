I audited three fixed reconstructions and could not construct any valid v8 tasks under the registered gates. I therefore did not run the held-out method comparison or request any language-model extraction.

| Scene / run suffix | Objects | Candidates | Valid v8 | Observation |
|---|---:|---:|---:|---|
| franka_sim / d4fced30 | 9 | 792 | 0 | Native start remained unstable through the uniform 60 s preparation limit. |
| franka_sim / d96382e8 | 10 | 1080 | 0 | The initial state drifted; later states developed robot-base contacts. |
| scan_seed42 / f95c5eb9 | 3 | 30 | 0 | The scene was stable, but all three single-rule top grasps failed. |

I classify all three as new layouts under the fixed name-multiset and 3 cm-median rule. However, the matched positions in both franka reconstructions remain close to the original scene: median shifts 6.8 and 13.1 mm. Their object sets or names changed. Only scan_seed42 provides a genuinely new placement, with three objects. I cannot claim generalization across three new placements.

I retained the following input issues by object:

| Run | Object | Recorded issue |
|---|---|---|
| d4fced30 | 9, book | Uncertain name; initial base overlap resolved during settlement. |
| d4fced30 | 18, magazine | Uncertain name; ambiguous fit, residual 28.64%. |
| d4fced30 | 19, tuna can | Uncertain name. |
| d4fced30 | 23, power drill | Poor/ambiguous fit, residual 70.83%; continued drift. |
| d4fced30 | 25, mustard bottle | Poor fit, residual 35.18%. |
| d4fced30 | 33, cereal box | Additional 2 s drift 6.33 mm at the original start. |
| d96382e8 | 21, cereal box | Ambiguous fit; base overlap resolved initially but returned in later windows. |
| d96382e8 | 42, cereal box | Ambiguous fit, residual 32.53%. |
| d96382e8 | 49, power drill | Poor/ambiguous fit, residual 67.01%; initial settlement movement 15.03 mm. |
| d96382e8 | 57, black can | Robot contact during later preparation windows. |
| f95c5eb9 | 90, banana | Poor/ambiguous fit 92.98%; moved 51.39 mm; fixed grasp penetrated 3.87 mm. |
| f95c5eb9 | 105, mug | Poor/ambiguous fit 91.99%; moved 90.26 mm; fixed grasp penetrated 9.03 mm. |
| f95c5eb9 | 107, power drill | Poor/ambiguous fit 92.21%; fixed grasp penetrated 8.98 mm. |

I also ran a supplementary source-world control without the robot. Both franka scenes passed 0/30 stability windows, and scan_seed42 passed 30/30, matching the whole-scene outcome with Panda. I checked the listed solver and physics options and found no differences. These controls remain outside v8.

I preserved the original geometry, physical properties and thresholds. I marked objects49,90,105 as input-quality issues, without excluding a task solely because of that label. I retained both the original 2 s attempt and every uniform preparation window through 60 s. These failures prevent task construction; they do not establish a planner or language-model failure. P1/P2/P4 have empty denominators, and P3 has no extraction trials.

I executed one unconstrained smoke move in each franka scene; both passed SAFE_DONE with payload. The scan smoke stopped at grasp construction and was not executed. I excluded smoke tasks from v8 by construction.

I also checked H-D3 on the sixteen previously seen development cases: 15/16 safe with payload, 8/16 meeting the preference, 7/16 meeting both. I21_left ran at 1.002 times the base speed; I08_left still failed tracking and ran at 1.072 times the base speed. I kept these results separate from v8 and did not tune after observing them.

I reproduced all 1902 candidate dispositions from the fixed inputs and independently recounted the native development witnesses. The original 78-test suite, including R1–R5 and negative controls, passed.

I recorded the experiment on branch `phase15-newscenes`. With the pinned environment and verified offline assets, I can reproduce the input audit from the repository root:

```powershell
git switch phase15-newscenes
python -m scoop.assets --offline
python examples/phase15/reproduce.py --inputs <local-upstream-checkout> --output <new-output-directory>
```

I bind every input to upstream commit `5da9893a8b46d0de290e17c4ea07ed5957d6716c` through the 83-file manifest. I provide the full audit, candidate rejections and preregistration under `docs/phase15/`. This is an interim report; the required observation window and final acceptance checks are still active.
