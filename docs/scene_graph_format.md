# Scene graph inputs

Use a directory containing:

```text
scene_graph.json
words.json
exported_objects.json
```

`scene_graph.json` contains `nodes`, support `edges`, `constraints.edges` and the graph parameter metadata. Each node needs an integer `id`, `centroid`, `bbox.min`, `bbox.max` and `primitive`. The primitive contains `type`, `position`, scalar-first `orientation` and `size`. Preserve any `physics`, mesh provenance and semantic labels required by the upstream rule implementation.

`words.json` contains `{"nodes": {"<id>": {"word": "...", "uncertain": false}}}`. Names should identify objects unambiguously. The local matcher retains the frozen ranking and ambiguity rule.

`exported_objects.json` is the original object-registration list. Each item has `f_label`, `type` and `mujoco` fields including `size`, `pos` and scalar-first `quat`. It binds graph semantics to the exported collision world. Match every graph node by ID.

| Primitive | Graph `size` | GELATO extent |
| --- | --- | --- |
| Cube | Half sizes | Twice the graph size |
| Plane | Half sizes, thin local z | Full x/y size; frozen display thickness |
| Cylinder | Radius, radius, half-height | Full diameter and height |
| Sphere | Full diameter | Graph size |

The world is in metres in the Panda base frame. The graph's primitive orientation is `[w, x, y, z]`. GELATO's frozen language parser uses forward/right/up as numeric `+x/+y/+z`; execution preserves the resulting numeric coordinates. Keep this parser convention explicit when using directional phrases.

For native execution, supply `scene.xml`, `settled_state.npz` and `scene_report.json`, or the exported mesh scene that the builder can combine with the Panda. Robot joints are `joint1` through `joint7`, the hand body is `hand`, carried-object bodies are `k_obj_<id>_cleaned`, and the table geom is `k_table`. Enabled robot colliders use group 5. A carried object has a free joint.

`settled_state.npz` stores full-world `qpos`, `qvel` and `ctrl`. An initialized task spec adds `object_id`, `goal`, `world`, `carried_record`, `initialization.object_goal`, `how`, `regions`, `constraints` and the three paths `scene`, `state`, `object_reference_state`. Relative paths are resolved beside the spec. `canonical` can bind the task to its extracted hard constraints. A positive matched `baseline_speed` is required for SCOOP retiming; the CLI measures the common initial-path execution when it is absent.

Regions retain the upstream `relation`, `other`, `min_m` and `max_m` fields. `how` contains `speed_scale`, optional `max_carry_height_m` and optional `max_tilt_deg`. Numerical reserves and the frozen table-height convention are centralized in `scoop/config.py` and measured TCP data in `scoop/resources/tcp.json`.

After a rigid layout change, update the native object state and graph using the same transform, recompute graph constraints and validate settlement. The registered layout sampler applies the original packing and native physics checks. A graph-only transform is not a new physical execution world.
