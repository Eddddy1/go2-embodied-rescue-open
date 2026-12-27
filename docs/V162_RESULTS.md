# v160–162 • Matched-time prediction, physical damping, and phase-local feedback

**9 cm isolated shape: 0/40 strict endpoints.** All forty normal-origin
trials actually release the first FL transfer, pass the second FR sampled
geometric certificate, and fail closed at the second actual incoming
dual-support check (stage185/step2220). No nonfoot forces. A phase-local
interpolated velocity feedback reference reduces actual clipped channels
but makes the FR sphere **farther above the nominal physical ground in all
16 matched trials**. Do not promote this control change. 5 cm independent
regression remains 8/8 strict per arm, no observed side or nonfoot loads,
all four actual support transitions; not identical native trace SHA.

| Phase | Actual matched trials | Native 2 ms steps |
|---|---:|---:|
| v160 9 cm diagnostic | 8 endpoint | 17,760 |
| v161 9 cm design | 8 × endpoint/interpolated | 35,520 |
| v162 9 cm independent | 8 × endpoint/interpolated | 35,520 |
| v162 5 cm regression | 8 × endpoint/interpolated | 53,760 |
| Total | 56 | 142,560 |

All 56 numerical-valid. 2,851,200 ordinary true native geometry distance
queries, 87,168 additional native primitive queries / 1,481,856 projection
axes, actual transformed shapes independently recomputed with preserved
numerical tolerance. 46/46 actual separating top manifold classifier
accepted / 92 clone forwards and 92 clone distance queries (not integration).
632 complete matched-time stage receipts; 6,528 actual native passive-force
buffer samples (recorded in v161/162, not retroactively in v160); no gradients
or full-course runs.

Frozen physical plant and guard: original isolated 9 cm second-strip shape
translated to center x=1.0, half-length .22. The original 5 cm fixture is
center x=1.0, half-length .23. Same 6.72s native budget, 2ms/24ms, 3SQP/100QP,
23.5Nm/30rad/s actual effort-speed limit, 5mm sampled geometry proof,
three consecutive >1N actual load samples for both incoming legs,
nonfoot/fall/body/terminal/solver rules. No change to swing horizontal or
vertical path, actual support release deadline, physical model or actuation
authority. Same native optimizer limits and proof mode as v159 baseline.
No original course or real hardware claim.

## v160: same-time dynamics prediction versus actual 24 ms outcome

The v159 diagnostic indicated a velocity PD burst after model feedforward.
The actual stage-start state, optimized x.stage(0/1), u.stage(0),
getFullAccelerationVector, force-frame names, joint references,
and actual per-native pre/post states were recorded. Compare actual **end
of the same stage** rather than an endpoint reference applied early in the
interval. In all eight fresh 9 cm endpoint arms:

| FR calf | Stage 181 (downward transition) | Stage 182 |
|---|---:|---:|
| Model start velocity rad/s | 0.604–1.436 | 8.305–8.334 |
| Model predicted end velocity rad/s | 27.076–27.294 | 20.705–21.178 |
| Actual end velocity rad/s | 8.305–8.334 | 5.096–5.241 |
| Model acceleration rad/s² | 1071.99–1109.81 | 516.67–535.18 |
| Native measured average delta-v / 0.024 s rad/s² | 286.40–322.07 | −133.70 to −127.86 |
| Actual minus predicted end velocity rad/s | −18.985 to −18.771 | −15.989 to −15.609 |

The optimizer's start state and actual measured start velocity match, and
the predicted stage change /24ms agrees with the model acceleration within
2.4e-11 rad/s². This is a real matched-time prediction gap, not merely
the consequence of comparing the actual start velocity to an endpoint
setpoint. At next stage the model predicts positive acceleration while
the actual joint decelerates. No assumption about causality from correlation.

The physical and upstream MuJoCo XML models were mapped by exact body/joint
names (12 matched bodies, all 12 joints). Upstream MuJoCo proxy total mass
15.206408 kg, actual nominal and low-friction same; actual high-mass and
combined 16.244558 kg. Actual armature .01 and frictionloss .2 match the
upstream proxy in all 12 joints. **Actual damping is 2.0 Nms/rad on every
joint versus .1 in the upstream MuJoCo XML**, a 20× parameter difference.
This comparison is of the two MuJoCo model configurations, not an assertion
that the optimizer's internal Pinocchio dynamics incorporates the upstream
XML damping. Inspection found no explicit actual damping correction in
the pinned SSQP inverse-dynamics wrapper.

In v161 and v162 the native solver buffers independently show
`qfrc_passive = −2.0 * pre_step_joint_velocity` for every measured joint.
For the 78 v161 baseline stage181 FR-calf clipped samples:
actual vel 4.284–8.276 rad/s, passive −16.553 to −8.568 Nm, actuator
17.017–20.144 Nm. Actuator + passive **partial** sum reaches just .464 Nm.
Native constraint and bias forces are retained separately; this is not
the full generalized torque balance or an identification of a unique
cause. The rough damping-only quasi-static motoring equality
`23.5 * (1 − v/30) = 2v` gives v≈8.44 rad/s;
gravity, inertia, actual contact and other joints change real dynamics.
The numerical proximity to the measured 8.3 rad/s is a useful hypothesis
for future plant/model matching, **not** proof of a hard speed bound.

## v161 / v162: phase-local time-aligned velocity feedback

Instead of increasing gains or advancing descent, use the measured
stage-start to endpoint velocity progression only for the FR leg during
the forecasted consecutive trailing-edge swing descending past the
far margin. The preceding transfer must actually have released; no
absolute stage is hardcoded in the activation; at the swing apex or
after planned landing leave the reference unchanged. At native
substep i use alpha=(i+1)/12 to interpolate the FR three-joint velocity
reference; all other joint velocity references, position target, feedforward,
physical clipping and guard predicates remain frozen.

In both fresh 9 cm cohorts the activation occurs stage181 in six runs,
stage182 in all eight (168 samples per arm); two low-friction groups
activate only at182. Diagnostic recomputation of the actual commanded
reference and velocity PD term matches archived values to the fixed
numerical tolerance. No deceptive comparison of a velocity target at
one time with plant state at another.

| Metric | v161 endpoint / interpolated | v162 endpoint / interpolated |
|---|---:|---:|
| FR actual clips | 78 / 44 | 78 / 44 |
| FR sphere z median (mm) | 26.582 / 27.970 | 26.573 / 27.961 |
| Paired z delta candidate − old | +0.713 to +1.391 mm, 8/8 worse | +0.712 to +1.392 mm, 8/8 worse |
| Actual incoming dual-support | 0/8 / 0/8 | 0/8 / 0/8 |
| FR sampled proof | 8/8 / 8/8 | 8/8 / 8/8 |
| Minimum exact FR edge (mm) | 12.435 / 12.435 | 12.435 / 12.435 |
| Full local success | 0/8 / 0/8 | 0/8 / 0/8 |

No new direct nonfoot contacts, but the existing RL/RR side samples stay
37/16 in both arms. Reducing clips by removing some velocity effort is
not an improvement in physical tracking. No change to the default.

On v162 5 cm fresh independent 8 matched starts, phase-local interpolation
activates 96 native samples per candidate cohort. Both 8/8 strict, all
32/32 actual support releases and geometry, side and nonfoot forces zero,
flags 31/2240 both, exact FR edge min 12.103mm both. Both remain safe under
this particular measured sampled rubric; no continuous safety claim and
not byte-identical trajectories.

## Decision and next module

We have several distinct, now quantified unresolved mechanisms for the
9 cm local fixture: actual actuator dynamics/optimizer prediction mismatch,
load/contact timing, near/exit geometry, and cross-leg coupling. The large
actual vs upstream damping difference and measured passive torque justify
a future model-identification/consistent planner study, but do not justify
another ad hoc foot timing, torque reserve or gain sweep tonight. The
phase-local interpolation replicated a negative endpoint outcome, and
there is no new eligibility to proceed to 13 cm or the whole course.

Park the repeated 9 cm tuning. The complete rescue project still lacks
task-level target-search/reporting evidence (navigation and locomotion are
not victim identification). A useful next independently measurable
deliverable is a **simulated rescue beacon/visual marker** benchmark using
actual native virtual-camera images, independent scenes with distractors
and occlusions, classifier/detector false alerts and miss rates, and
measured localization/bearing error relative to offline truth. A marker is
only an instrumented rescue proxy, not a human/victim detector, real
sensor validation or evidence of complete rubble-search autonomy.
No real person identification, no targeting function. Retain actual
known navigation bounds and report uncertainty. This starts a distinct
research module rather than filling more gait phase numbers.

References (inspiration only):
[SSQP v0.3 source](https://github.com/upatras-lar/ssqp/tree/v0.3),
[Terrain-Aware Whole-Body MPC](https://arxiv.org/abs/2612.38079),
[Adapting Strong Receding-Horizon Quadruped Stair Policies](https://arxiv.org/abs/2612.40820).

## Reproduce

```bash
python -m training_public.terrain_time_alignment_trial_v160 --upstream ../ssqp_upstream --cache ../.asset_cache --split diagnostic --shape nine --variants endpoint --out evidence/terrain_v160_diagnostic
python -m training_public.terrain_time_alignment_trial_v160 --upstream ../ssqp_upstream --cache ../.asset_cache --split design --shape nine --variants endpoint interpolated --out evidence/terrain_v161_design
python -m training_public.terrain_time_alignment_trial_v160 --upstream ../ssqp_upstream --cache ../.asset_cache --split test --shape nine --variants endpoint interpolated --out evidence/terrain_v162_test
python -m training_public.terrain_time_alignment_trial_v160 --upstream ../ssqp_upstream --cache ../.asset_cache --split parity --shape five --variants endpoint interpolated --out evidence/terrain_v162_parity
python -m training_public.terrain_time_alignment_audit_v162 evidence/terrain_v160_diagnostic evidence/terrain_v161_design evidence/terrain_v162_test evidence/terrain_v162_parity
python -m unittest discover -s tests
```

The historical diagnostic archive was written before passive solver-buffer
logging was added in v161; rerunning now additionally archives these
buffers without changing the controls. The reported diagnostic count
excludes any unrecorded data.
