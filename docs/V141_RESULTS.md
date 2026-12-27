# v139–141 — four-leg native geometry and forecast-detected support events

## Frozen local scope

Original 5 cm raised strip, exact known box geometry (center x=1 m, half
width .23 m, fixed far edge x=1.23 m); exit target 1.342 m. Same 6.72 s,
0.30 m/s command, terminal stage 260, 2 ms native / 24 ms planner,
three SQP / 100 QP, original actuator caps 23.5 Nm / 30 rad/s, frozen
physical and solver guards. No hardware, complete rescue course,
perception, training gradients or default promotion.

v138 qualified the FL trailing-edge event but not other legs. This batch
records every native step, all four legs, five collision geometries each,
with actual ground/top/side loads and planned support transition. For
each native step, native signed geometry and conservative positive world
AABB separation are queried. **20 native distance queries per actual
dynamics step**. Audit cohort stores every raw+bound result losslessly
in separate compressed raw tensors. Subsequent cohorts store the exact
raw+bound witness of each leg's nonfoot minimizer and its original geom
index, plus exact foot raw+bound, all actual positions/loads and plans,
for every native step. The full raw arrays were evaluated, but non-minimum
nonfoot raw samples of the latter runs are not retained; source array hash,
full query count and native-zero/AABB aggregate are recorded. Duplicated
legacy FL-only trace is omitted with digest because exactly the same
motion is represented in the all-leg witness trace. Original physical
route/solver boundary receipts and native counts remain.

## v139 all-leg audit

8 fresh original-domain groups, frozen v138 FL-specific plan. All 8
strict physical local successes, 26,880 native dynamics steps, 537,600
actual distance calls, no nonfoot load or side-loaded foot sample.

At each current swing period, recorded actual forecast source on top and
destination on ground beyond far edge. Four events are consistently
found: FL boundary 170, FR180, RR230, RL240. At the current model's
actual outgoing planned departure, only FL had the incoming pair
physically confirmed (8 of 32 total events). Remaining incoming pair
confirmation came after release. Minimum full-motion nonfoot geometry
distance ranges remained positive; weakest per-leg over eight runs:
FL 21.267 mm, FR 11.818, RR 17.705, RL 22.784.
Old conservative full exit windows reveal FR and RR foot margins below
5 mm, despite full physical success. Top contact is treated separately;
contact force/kinematics timing makes it wrong to infer an unintended
side collision merely from a low-distance liftoff sample.

## v140: forecasted event-driven departure

Event selection no longer uses absolute stage numbers. On current
forecast, detect a planned previous swing source on top and target below
the far edge. Before the event boundary recompute forecast; after it
retain the last forecast because the upstream landed target is overwritten.
Use incoming planned touchdown at boundary+3, outgoing release no later
than boundary+5; actual measured incoming load confirmation and
conservative entire-prefix reserve retained in the guarded arm. No
physical clock delay. Diagnose all four known-strip crossings, including
consecutive events 170/180 and 230/240.

8 fresh matched groups x 3 arms = 24 attempts, 71,520 native steps,
1,430,400 geometry calls, all numerical valid.
- Frozen FL-specific reference 8/8 original strict, only 8/32 incoming
  confirmation at actual departure.
- Forecast-driven fixed departure, **8/8 strict, 32/32 measured pair
  confirmations at actual release**; all four edges discovered in all
  groups. FL minimum full-motion nonfoot separation 21.234→21.063 mm
  slightly smaller; FR 11.777→29.423, RL 22.784→30.026, RR 17.765→28.226.
  However FR/RR/RL conservative full-window foot reserve remains below
  5 mm; zero of eight passes the old all-four full-window criterion.
- Forecast-driven conservative guard: **0/8 strict**, all reject at
  boundary180 + 5 (step2220). Both incoming contacts confirmed but FR
  prefix margin too small. All 8 reject before rear events. No physical
  nonfoot/fall/side collision or numerical/solver exceptions.

The result is not a claim that the old conservative guard was unnecessary.
It exposed a real criterion mismatch: a sphere's rotated world AABB
can give a substantially smaller positive separation than its exact
distance to the box; early liftoff also approaches intended top contact.

## v141: exact foot geometry and distinct phase diagnostic

Analytic signed sphere-to-box distance, computed from actual native
geometry (four foot geoms type sphere, radius .022 m; actual fixed box
center/half size and rotation verified), was checked independently against
native signed distance across all steps/legs. **Maximum absolute
difference 0.0 m in the archived data**. This analytically exact foot
distance is an alternative to the conservative lower bound, not a
change to the 5 mm threshold. Original conservative full-window
criterion is still computed/archive-verifiable and is not passed.

Separate **phase-specific diagnostic**: whole nonfoot exit window ≥5 mm;
exact foot distance ≥5 mm once its horizontal sphere extent meets the
trailing edge (center x≥1.208); before that, no unsupported negative
signed distance or actual side load; actual simultaneous incoming
pair >1 N correct surfaces for 3 native samples before release. FL's
old full-prefix conservative 5 mm gate additionally retained. Check
actual whole sampled window including after release. This is not a
relabeling of old full-window qualification nor a hardware safety claim.

8 fresh matched groups x 2 (fixed event departure and new measured
phase-specific gate): 16 actual attempts, 53,340 native steps, 1,066,800
geometry queries, all numerical valid. Results:

| Metric | Event fixed | Event phase-specific gate |
|---|---:|---:|
| Original strict local success | 8/8 | 7/8 |
| All four actual incoming confirmations, strict complete | 8/8 | 7/8 |
| Confirmed event receipts | 32/32 | 31/32 |
| Full phase-specific joint criterion | 7/8 (post hoc) | 7/8 |
| Old conservative whole-window all-four joint criterion | 0/8 | 0/8 |
| Exact foot edge distance >=5 mm | 32/32 events | 32/32 events |
| Minimum true sampled exact edge foot FL/FR/RR/RL (mm) | 19.103/6.436/13.129/6.555 | 19.103/6.436/13.079/6.659 |
| Minimum full-motion nonfoot FR/RR/RL (mm) | 29.431/28.227/30.019 | 28.951/28.231/30.019 |
| Nonfoot force / side-loaded foot events | 0 | 0 |

In each of eight phase-specific runs, FR actual support releases at
184 rather than 185, demonstrating that event guard actually determines
timing. Seven complete all four, one low-friction nominal-pose trajectory
rejects at 245 (step2940), despite sufficient exact edge distance and
actual incoming load. Early RL liftoff at native step2833 (stage236)
had sphere center x1.197920/z.069810, exact signed top distance
-2.190 mm while reported load zero; step2834 had -1.083 mm and a small
top normal load .0118 N. Fixed event companion also has -2.194 mm at the
same liftoff and succeeds original physical criteria. This is **not**
a demonstrated hard nonfoot collision. Contact-force receipt comes
from dynamics evaluation and geometry from post-step kinematics, and
the physical contact model can permit small signed overlap. Conservative
rejection correctly exposes unresolved liftoff geometry/force timing;
we do not waive it, extend budget, or proceed to higher strips.
The result also shows the next swing compressed to five planning ticks
can be the new limiting factor.

## Decision

Useful structural improvement: event-driven forecast detects all four
exits and obtains physically confirmed pair transfer in ungated fixed
departure with a much stronger nonfoot margin; geometry-correct
phase-specific pilot still loses one original success. No old all-leg
full-window conservative qualification; **no 9 cm experiment this
batch**. Next prioritize physically synchronized contact/geometry
receipt around RL liftoff and continuity-aware lift/sweep reference
when sequential overlaps compress the following swing. Actual sphere
signed distance, contact manifold vs force lag, foot center path and
whole-leg geometry should be independently recorded. Do not solve the
problem by silently relaxing a clearance threshold or treating intended
top contact as an unsafe side collision. Keep all original endpoint
guards and use fresh paired groups.

Total v139–141: **48 actual single-strip native normal-origin attempts,
151,740 native 2 ms dynamics steps, all numerical valid; 39 physical
strict successes and 9 fail-closed simulated rejections; zero nonfoot
force, side-loaded foot events, falls, numeric or solver exception;
3,034,800 actual distance queries (20 per integration step), not
additional dynamics steps; zero training gradients or full-course
routes.** 8 + 24 + 16 actual attempts, separately counted.
