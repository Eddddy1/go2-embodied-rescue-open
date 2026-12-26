# v47: bounded unloaded-support replant calibration

Actual physical replant is proposed only when an other foot has at most 5 N
normal load and the two remaining other feet are loaded. Sample offsets
within 70/100 mm about the measured foot, reject unsuitable ground
height/spread, corridor or triangle area/proximity; test a bounded joint-space
command from the existing control state. Keep the original v40 hard
posture, force, envelope and whole-route constraints. A proposal is not a
physically attainable reference. Native six-control replant requires target
error ≤25 mm, load >5 N, support area ≥0.015 m² and nonfoot force <12 N.
Strict step additionally requires the unchanged original unload, reach and
loaded-dwell criteria. If no candidate, hand back to original v40 PREPARE.

Matched fresh development: 90 courses, 512,505 native 2 ms substeps, 18 common valid unique seeds.

| Arm | Goal success | Exits | Falls | Contacts | Valid | Actual plans | 6-control replant | LIFT | Strict step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| old_reverse | 4/18 | 7 | 3 | 2 | 18 | 0 | 0 | 0 | 0 |
| v40 | 3/18 | 8 | 3 | 2 | 18 | 0 | 0 | 1 | 0 |
| center | 3/18 | 9 | 3 | 2 | 18 | 0 | 0 | 1 | 0 |
| replant | 4/18 | 8 | 3 | 2 | 18 | 1 | 0 | 1 | 0 |
| replant_wide | 4/18 | 8 | 3 | 2 | 18 | 1 | 0 | 1 | 0 |

Development winner under numeric, risk, goal, local success, physical
replant order: **old_reverse**. Strongest new mode **replant**
is frozen for falsification even when not development winner. No learned
gradient updates, and no old diagnosis seed used in calibration.

The initial implementation pilot was interrupted by a recursive fallback
method caused by temporary class substitution; fixed the frozen base method
reference and reran all scored routes. Interrupted pilot steps are not part of
the reported counts. Seed 46025 has one candidate in each new arm and the
route completes after preparation abort; not a local replant success.
