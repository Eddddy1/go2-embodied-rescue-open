# v44: fresh native calibration of support preparation

Two analytic alternatives are evaluated against exact v40 PREPARE and the
same v37 reverse recovery comparator, all with the v39 inward-slip first
prefix and fresh normal-origin courses. No model gradient updates or real
robot deployment. Both new alternatives recompute COM centering from the
three other anchor positions, limit translation and body rise, damp lateral
velocity, preserve the original hard envelope/posture and support guards,
and permit 60 PREPARE controls rather than 42. Seek additionally lowers an
unloaded support foot at a capped rate, withdrawing the extra command when
load is detected. The existing swing, reach, lower, dwell and whole-course
guards remain unchanged. These controller changes are bundled; the effects
of longer preparation and feedback are not separately identified.

Data: 18 unique development seeds, 4 arms (72 full native courses), with a
common matched first prefix. Only 4 seeds actually triggered PREPARE per
contact arm. No candidate enters LIFT in this fresh development cohort.

| Arm | Goals | Falls | Exits | Contacts | Numeric valid | Strict step |
|---|---:|---:|---:|---:|---:|---:|
| v40 | 3/18 | 2 | 8 | 1 | 17 | 0 |
| center | 2/18 | 3 | 8 | 1 | 17 | 0 |
| seek | 2/18 | 3 | 8 | 1 | 17 | 0 |

The conservative development key prefers v40. The best *new* candidate
(center, tie broken toward simpler mode) is frozen for independent
falsification, not selected for promotion. Additional PREPARE duration and
feedback did not solve the problem. All four intervention cases encounter
support/force/posture limitations: 44062 stalls with persistent nonfoot
contact or invalid support polygon over 60 controls; 44000 and 44024 exit
the allowed outer margin; 44002 violates the inner margin.
Do not fit a ranker or claim learning from just four independent positive
trigger groups with zero strict local successes. Native simulation reports
and fully recorded audit traces are under `evidence/prepare_recovery_v43`.

The same v37 reverse comparator achieves 3/18 with 6 exits, 2 falls,
1 contact, and 17 numerically valid courses. Total native development count
is 415,777 physical steps. One shared seed produces a numerical failure
before the candidate intervention; it remains in all-attempt denominators.
