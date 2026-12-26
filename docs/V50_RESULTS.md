# v50: earlier contact-aware intervention

Two predeclared thresholds use measured rise at the v40 60 mm proposed
step, local terrain patch height spread, a currently lightly loaded foot,
three other supports, triangle area, low nonfoot force, pose and velocity.
When a candidate passes, perform the unchanged v40 release skill before
the old nonfoot-snare trigger; otherwise the original reactive controller
remains available. The skill uses existing motor/geometry/force guards.
No instantaneous physical repositioning or learned policy claim.

Fresh shared development: 72 courses; 422,039 native steps; 18 common valid unique seeds.

| Arm | Goal | Exits | Falls | Contacts | Valid | Early intervention | Early LIFT | Early strict step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| old_reverse | 4/18 | 9 | 1 | 1 | 18 | 0 | 0 | 0 |
| v40 | 3/18 | 12 | 1 | 0 | 18 | 0 | 0 | 0 |
| early_strict | 4/18 | 11 | 1 | 0 | 18 | 5 | 3 | 2 |
| early_permissive | 3/18 | 15 | 0 | 0 | 18 | 9 | 6 | 2 |

Development winner: **old_reverse**. Best new arm
**early_strict** is frozen for independent falsification. Unlike the reactive
replant experiment, two early strict local steps are achieved on fresh
development seeds 49062 and 49080, with measured lift 0.1244 and 0.1032 m,
reach 0.0593 and 0.0584 m respectively. Only 49062 finishes the whole route;
49080 exits the corridor 1.934 s after strict dwell. 49020 completes after
a non-strict preparation timeout. Permissive trigger increases interventions
but regresses exits. No gradient-based training; two successes are insufficient
to fit a generalizable learned selector.
