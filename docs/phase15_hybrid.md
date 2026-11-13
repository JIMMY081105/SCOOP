# Direction timing for the held-out scene protocol

This branch prepares an experimental H-D3 comparison. The held-out task set and final preregistration are not frozen yet. No held-out outcome is claimed here.

`scoop.hybrid.development` is copied byte for byte from code commit `aee9da8c965d810fca9d0624f326d2139ce8c1d2`. Its SHA256 is `5a635738dc347e12127c1368e8863400c2464aea55b6dd4fe32c0e0decb3c79a`. The original H-D2 implementation is not edited.

H-D3 uses the same proposal, bounded position IK with soft orientation, every saved orientation error, joint mixture, dense state check and native executor. Only the direction/distance timing policy differs. Speed preferences retain the H-D2 ratio policy.

For a direction/distance preference, let `v` be the complete native SCOOP base execution's measured hand path length divided by its duration. Let `L` be the mixed hand path length and `dt0` the original SCOOP retimer's intervals at the configured base target. H-D3 computes:

```text
dt_requested = dt0 * L / (v * sum(dt0))
dt_lower = max(original minimum segment time, original joint displacement / 0.35)
if SLOW applies: dt_lower = max(dt_lower, dt0)
dt_final = max(dt_requested, dt_lower)
```

This targets the measured base average hand speed, with original bounds allowed to make it slower. It does not apply GELATO's ratio to direction/distance. The same original state and speed checks run after retiming. The execution speed ratio in `[0.95, 1.05]` remains a diagnostic, not an acceptance gate.

The old sixteen cases are used only for the required DEVELOPMENT check before the final holdout freeze. The code and synthetic clock checks are recorded before that check. Crashes may be corrected; outcome-based parameter selection is not permitted.

The fixed top-grasp rule for new objects is a single original primitive/TCP top target with original clearance and IK checks. It does not search yaw/depth after seeing a method outcome. Two reconstruction smoke cases passed. The scan smoke has no valid grasp under this rule; that limitation is retained, not repaired using mesh truth or hidden by removing a task after evaluation.
