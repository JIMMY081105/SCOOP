# Shape and SCOOP timing development

This branch is DEVELOPMENT / POST-HOC. It uses the same previously inspected cases, so its observations do not enter preregistered conclusions. The published main branch and release tags retain the validated implementation.

The optional Python API is `scoop.hybrid.development.adapt(spec, base_reference, output, preferences)`. Supply the same initialized hard TaskSpec and a newly planned SCOOP reference. Original GELATO receives soft records only. Its Cartesian proposal is converted using the original bounded weighted pose fit; position acceptance stays fixed, orientation becomes a soft objective and every waypoint error is saved. Original native state, contact and tilt checks remain hard.

Every descending alpha mixes joint geometry, then uses the original SCOOP retiming formula. The configured base speed is the original planner input `baseline_speed * how.speed_scale`. The requested target multiplies that value by GELATO's proposal/input average-speed ratio. Average speed means Cartesian path length divided by the duration obtained from each raw GELATO trajectory's own speed fields. Those clocks determine the ratio only. They are never used as the final reference clock. The original speed reserve, segment floor and joint cap remain fixed; applicable SLOW caps still limit the target and are checked afterwards.

Alpha zero preserves the base joint geometry, with a regenerated SCOOP clock. It is not the primary implementation's promise of byte-identical complete reference arrays. Original execution, semantic scoring and payload replay remain unchanged. Preference metrics still use actual native executions and the original fixed criteria. New scenes and new tasks require later independent evaluation before any release decision.

The outcome-informed protocol, code freeze, genuine AC and memory admissions, native witnesses and per-unit comparison reports are maintained outside runtime dependencies. No new release tag is issued from this branch.

## Frozen development issues

The [S6 results notes](results.md#s6-known-issues-and-constraint-limited-requests) explain unrequested speed changes, the retained native tracking failure, and constraint-limited faster requests. No further algorithm iteration or native rerun was made.

## Future direction timing policy

The [S7 clarification](results.md#s7-clarification-of-the-i21-left-speed-side-effect) explains why changed geometry and configured-speed retiming can raise average speed. A later direction-preference design must declare preservation of original average speed or duration, and reserve the GELATO speed ratio for speed preferences. This proposed policy is not implemented on this frozen development branch.
