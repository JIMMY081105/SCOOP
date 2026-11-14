# Carry path service

I check and, when needed, replan the TCP polyline for an already grasped object.
The service uses Python's standard library and processes one request at a time.

```sh
sh scoop_service/run_scoop_service.sh --port 8773 --planning-timeout 5
```

```powershell
./scoop_service/run_scoop_service.ps1 --port 8773 --planning-timeout 5
```

Set `PYTHON` to choose an interpreter. The default address is loopback.
`GET /v1/health` checks availability. `POST /v1/modify` takes the same fields as
the pipeline's `GelatoRequest` and returns `GelatoReply` fields.

I keep an accepted nominal path unchanged. Otherwise I search a finite
rectilinear grid at obstacle boundaries. Both paths use the same checker.
The checker samples every segment at at most 5 mm and also uses an exact
segment/box intersection test so that thin obstacles cannot fall between samples.
Obstacle boxes are used as supplied; they are already expanded by the pipeline.
Obstacle boundary contact is allowed by `TransportProblem`.

The result reports accepted-path sample counts and minimum margins in `checked`;
`search_checked` additionally counts nominal/candidate checks. A negative margin
identifies penetration or a height excess. Counts are per constraint/box test.
There is no completeness claim for the search grid. The default total planning
budget is five seconds; a failed search or timeout returns no path.

`max_carry_height_m` limits the carried object's bottom above the table. I convert
it to a TCP ceiling as `floor - c + max_carry_height_m`. Here `c` is the skill's
object-bottom clearance. The request may supply it as
`scoop.object_bottom_clearance_m`; otherwise I use `--assumed-clearance` (default
0.015 m, the pipeline skill's default). The zero-change Gelato route omits this
metadata, so `info.assumptions` states that assumption. Set the launch parameter
to the actual skill value if it differs. `info.height_reference` records the
formula, values, source and resulting TCP ceiling. The cap includes both endpoints.

Every `keep_out` box is a forbidden XY column, including entries marked
`is_target=true`. There is no destination exception. A target conflict returns
`refused_goal_in_keep_out` with `info.conflict_with_target=true` and its label/text.
`--keep-out-xy-margin-m` expands these columns horizontally (default 0 m); request
metadata `scoop.keep_out_xy_margin_m` overrides it. The carried object's footprint
is absent from the request, so I check the TCP point plus this configured margin.
All points and boxes share the pipeline's robot-base/world coordinate frame.

I check the returned TCP polyline only. I do not enforce speed, object tilt, full
arm collision, self collision, or the actual executed TCP interpolation. The
pipeline performs its existing discrete IK and collision checks separately.
There are no language-model calls.
