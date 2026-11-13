# Amendment A1: frozen six-task cohort; method evaluation running

A1 registration was pushed as45af444a5f51777b6758c260379455fe96b90050 and verified
against the remote at2026-11-13T03:16:07.571757+00:00 before any A1 method.
The registration SHA is3449b1e0b9d5f162f9b66f3338ac01062b6a26363a26d5a368784f450857b255.
A0 remains a separate immutable zero-task attempt.

| Scene | All candidates | Selected A1 tasks | Whole-scene stability |
| --- | ---: | ---: | --- |
| franka / d4fced30 | 792 | 0 | false |
| franka / d96382e8 | 1080 | 0 | false |
| scan_seed42 / f95c5eb9 | 30 | 6 | true |

The original36-candidate grasp search found13 clean selections among22objects.
All three scan objects have one fixed shared grasp. Every candidate and rejection
is retained in the indexed candidate parts. Reference answers were written before
any model request. No selected task has an explicit keepout region, and all6 use
objects flagged poor or ambiguous. No further admission relaxation is planned.

The two franka reconstructions retain almost the original matched positions;
changed object sets/names produce their formal new-layout classification. Only
the three-object scan has a new placement. This study cannot support a claim of
generalization across three distinct layouts.

Fourteen analytic/frontend mock controls passed. Worker preflight independently
checked the old16 native witnesses and effective wrong-object/drift controls.
The full A1 suite had77 passes and one R7 prose finding. After changing only
progress wording, all5 portability/scan checks passed; the scanner was unchanged.
The publication scan had zero findings. The original A0 suite passed all78 tests.

P1 is running serially. Common native baseline prerequisites are excluded from
method success counts. P1/P2/P3/P4 conclusions and independent recount are pending.
The earlier reports in the parent directory describe A0 only until they are
explicitly revised with the completed A1 results. Fresh A1 construction reproduction
is provided byexamples/phase15_A1/reproduce.py and has not yet been executed.
