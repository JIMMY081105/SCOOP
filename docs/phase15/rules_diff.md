# Pinned rule differences

New scenes use stored constraints and stored rule parameters. Original-scene behavior must remain unchanged. No old rule recomputation may replace saved new-scene edges.

The inspected changes alter meaning as well as wording:

- Contact-mode advice is now uniformly `push better`, with per-cause checks; the older implementation could emit `push only` for an excessive width. The adapter retains the saved advice and does not invent an old hard prohibition.
- Pre/post phases use `pre-contact` and `post-contact`. The extraction summary and inherited-edge audit include these saved phases only for the new format; original graph prompts and behavior retain the old path.
- A new unsafe-spatial edge A -> B denotes a route toward B that passes the objects in `values.via`. It does not mean B itself is the forbidden object. The stored-edge adapter creates regions around the saved via objects, using the unchanged saved relation and box parameters. Explicit instruction edges continue to name their region object directly. Every per-object old/new interpretation is in scene_audit.json.
- The newer upstream query's generic keepout API can enumerate semantic hazards beyond saved route edges. This experiment follows the directive's stored-edge contract instead, and does not silently recompute new edges using either rule version.
- The params source changes scene/run path templates, physics-input locations and descriptive text. All three graphs' saved constraint-parameter dictionaries exactly equal the original graph's dictionary; the audit reports zero numerical parameter differences. The new stored semantics also retain carry properties, mass and contact-test explanations.

No graph primitive, pose, mass, friction, fit flag, name or stored edge was repaired. Native name spelling and imported XML default scoping are compatibility adaptations, separately checked against compiled standalone mesh-world parameters and vertices.

- scene_constraints.py: changed definitions _seg_box2, carry_hazards, carry_properties, compute, label_text, params_view, print_constraints, source_rows; full byte/line diff in rules_scene_constraints.py.diff. Old SHA256 e6db7c0294ee76d9f285b202c0cf86792d62330cd10d12fb128b4541dc54e099, new c399efd545db5a93aeb4098f4c1392755321ceffa92aa3530daf777cb6df2a2a.
- scene_graph_params.py: changed definitions none; full byte/line diff in rules_scene_graph_params.py.diff. Old SHA256 ef5c1e1413400b7c5a0bc3911ed691dc595294fe5d604968e1b82b0aac1f39b4, new 74bb1bec07281a6de324decf4a63c6ab19391fbe7c2ec6b82303aef4a1553b5c.
