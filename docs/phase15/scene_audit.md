# Scene input audit

| Run | Classification | Objects | Fit poor / ambiguous | Moved >1cm | Stored-edge adaptation |
| --- | --- | ---: | ---: | --- | ---: |
| 20261110115037-d4fced30 | new layout | 9 | 3 | [] | 9 objects |
| 20261111042837-d96382e8 | new layout | 10 | 3 | [49] | 10 objects |
| 20261112140221-f95c5eb9 | new layout | 3 | 3 | [90, 105] | 3 objects |

Classification follows the prerequired identical-name-multiset rule. Matched-centroid medians of the two franka scenes are small; their changed object sets cause the formal new-layout label. This does not establish broad layout novelty.

Every object ID, uncertain name, primitive size, mass/friction/CoM, fit flag, incident constraint, displacement and base distance is in scene_audit.json. Original mesh vertices, compiled inertial values and collision settings were compared exactly against the standalone export. Only identifier spelling, namespace, asset references and isolated default inheritance were adapted; no source geometry/physics/parameters were edited.

Saved post-contact unsafe-spatial edges describe a route endpoint plus via objects. The adapter makes regions around the saved via objects, rather than the route endpoint. Explicit extraction edges still name the region object directly. Raw edges and graph parameters are retained. New-layout tasks and method outcomes have not yet been generated or measured.
