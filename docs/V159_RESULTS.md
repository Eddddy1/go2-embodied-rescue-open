# v157–159 • Optimizer effort bounds versus actual PD + motor envelope

**9 cm isolated original second-strip shape: no full local success, 0/56.**
The model's optimizer does have native effort constraints, but the default
calf limit is much larger than the physical project plant. Matching the
planner's static bound to the plant and accounting for a measured PD reserve
did not produce the second actual FR transfer. A global FR-calf reserve
caused a reproducible physical collision regression in other limbs before
that transfer. We do not promote the candidate. The 5 cm regression test
retains 8/8 original strict endpoints in both native and statically matched
optimizer arms, but is not byte-identical.

| Cohort | Actual matched trials | Native 2 ms steps | Outcome |
|---|---:|---:|---|
| v157 9 cm diagnostic | 8 native | 17,760 | 8 FR gate rejects |
| v158 9 cm design | 8 × native/static/reserved | 52,521 | 0/24 endpoints; reserve 4 physical nonfoot stops |
| v159 9 cm independent | 8 × native/static/reserved | 52,408 | 0/24 endpoints; reserve 4 physical nonfoot stops |
| v159 5 cm parity | 8 × native/static | 53,760 | 16/16 strict endpoints |
| Total | 72 | 176,449 | 72 numerical-valid |

3,528,980 ordinary actual all-leg native distance queries; 96,196 additional
native primitive queries, 1,635,332 projection directions, every archived
primitive proof independently recomputed with the existing numerical slack.
55/55 actual separating top-manifold decisions accepted (110 clone forwards
and 110 clone distance calls, not integration). 41,281 actual native
torque-component samples, no gradient updates or original full-course runs.

The original physical simulation contract is unchanged: 9 cm original
second shape translated to center 1.0, half-length .22; 5 cm original shape
center 1.0, half-length .23; 6.72 s actual budget, 2 ms step, 24 ms MPC,
3 SQP/100 QP, physical 23.5 Nm/30 rad/s motor envelope, actual nonfoot,
fall, lateral, support, 5 mm clearance, terminal and convergence gates
unchanged. All arms use the v156 sampled prospective actual-contact proof.
9 cm keeps .708 near-entry region and original swing timing; no added
actuator authority, early-descent ticks, floor or target changes.

## v157: audit the solver's actual bounds, not just XML

The pinned source SSQP v0.3 uses `ReducedInverseDynamics`. Its
`Model.finalize` (not constructor) accepts custom torque/velocity bounds.
The source appends inverse-dynamics torque constraints as the final 12
rows in every nonterminal stage; all actual finalized bound vectors were
read back and validated on the 20 stages. Canonical actuated order is
FL/FR/RL/RR × hip/thigh/calf, explicitly verified from
`getOrderedActuatedJoints()`. Native optimizer bounds:
`[23.7,23.7,45.43] Nm × 4`, native joint velocity bounds infinite.
Static matching sets optimizer all-joint torque 23.5 and velocity 30.
The reserved variant additionally limits only FR calf optimizer torque
to 12.4 Nm; all other planner joints remain 23.5/30. Actual physical
motor command clipping is *identical in all arms*.

The actual torque request is decomposed in canonical joint order:
`request = feedforward + PD_position + PD_velocity`.
Every sample independently reconstructs the same total and the applied
physical speed-dependent clip (per-channel actual lower/upper envelope).
Fresh v157 native 8/8 first FL release, 0/8 FR actual support, 8/8 FR
geometric proof. 78 clipped FR calf samples during stage181.
**0/78 feedforward-alone physical-limit violations** in these clipped samples:

- feedforward: 15.353–15.671 Nm;
- PD_position: 0.00500–0.00640 Nm;
- PD_velocity: 3.764–4.591 Nm;
- physical positive torque available minimum: 17.0168 Nm;
- max torque lost to clip: 2.452 Nm.

The measured maximum PD sum 4.5971 and minimum physical high 17.0168
give a conservative static optimizer reserve 12.4197 Nm; floor to
12.4 Nm yields the reserved research arm. This is a test of a static
reserve, **not** an exact dynamic coupling constraint nor a prediction
that PD magnitude is constant. The FF term already fits the physical
speed envelope at the observed problematic samples. Simply bounding
the solver feedforward at 23.5 cannot address these particular clips.
The measured final FR sphere z 23.555–30.665 mm, still above nominal
22 mm contact sphere radius.

## v158 design and v159 fresh paired test

All native and static 9 cm trials reach the first FL and fail at second
FR, with FR geometry satisfied and 0/8 actual pair support in each cohort.
Static matching does not meaningfully resolve clipping: 78→76 actual
clipped channels in both fresh cohorts, max loss remains about 2.45 Nm.
In v158 end sphere z median 26.842→27.193 mm (worse); independent v159
26.583→25.797 mm (slightly better), still no FR support. Independent
exact FR edge min 12.436→12.119 mm. No actual nonfoot forces, but
RR/RL side-loaded sample counts remain 16/37 in both v159 arms.

The global FR-calf reserve arm is a negative result:
- Design: only 3/8 first FL release, 4 physical nonfoot stops, 1 earlier
  FL guard rejection. All four collisions are actual **FL calf** contacts.
  Peak actual nonfoot force 91.194 N. RR side-loaded samples 115 vs 16
  (different stop scopes; not a clean equal-horizon effect).
- Independent test: only 2/8 FL release, 4 actual FL calf collisions,
  2 earlier FL guard rejections; peak actual nonfoot 91.980 N. All 8
  physical collisions occur in the high-mass/combined domains; native
  and static paired arms have none. This demonstrates strong coupling:
  a *global* single-joint prediction restriction changes support before
  the intended leg descends.
- Only three design and two independent reserved runs reach the full FR
  descent observation. On these same pairs, the native 10 clipped
  channels per run drop to zero reserved, but the actual end sphere z
  gets worse: design paired 30.664→34.531, 30.556→35.913,
  23.564→33.071 mm; independent 30.645→36.311 and 30.562→34.396 mm.
  Scope-mismatched aggregation would incorrectly suggest a useful motor
  improvement. The result instead shows that reducing clips does not
  ensure tracking or safety. Other reserve runs stop too early for this
  comparison. No candidate is promoted.

On independent 5 cm, native/static both 8/8 strict, 32/32 actual support
and certified releases; zero actual nonfoot force and zero side-loaded
samples. Old corrected geometry/contact gate also 32/32 per arm; older
literal predicate 22/32 vs 24/32. Solver flags 34→42 /2240, not a benefit.
The original five-cm qualification is not disturbed; the tightened
planner changes trajectories and is not adopted as a default.

## Next physical question

Do not reduce global torque bounds further or tune higher PD gains.
The observed clipping added ~4 Nm from the **velocity** feedback term,
while the stage's feedforward was already within the actual speed envelope.
The upstream loop holds the optimizer's next-stage joint velocity
target across all twelve 2 ms substeps of a 24 ms interval. It is now
important to compare matched-time model predictions to actual plant
velocity/acceleration, rather than assume this endpoint setpoint is
reachable immediately. Record the stage start state, next optimizer
q/v, model acceleration/forces if available, actual per-substep q/v,
physical motor cap and support/contact conditions. A phase-local
time-aligned reference interpolation or dynamics-aware feedback candidate
can then be evaluated on an unchanged plant, while retaining true
support proof, all safety gates and the known 5 cm regression. Do not
claim that reducing the PD burst necessarily improves touchdown: it may
reduce useful acceleration. Separate physical progress from lower
requested torque and reject any earlier leg collision regression. If the
next mechanism does not improve real joint outcomes, shift the research
toward other unresolved project evidence rather than repeat global
parameter sweeps.

Paper context (not reproduction):
[Terrain-Aware Whole-Body MPC](https://arxiv.org/abs/2612.38079);
[Adapting Strong Receding-Horizon Quadruped Stair Policies](https://arxiv.org/abs/2612.40820):
distinguish tracking/actuator dynamics from action-selection errors.
[SSQP source tag v0.3](https://github.com/upatras-lar/ssqp/tree/v0.3).
No hardware results.

## Reproduce
Pinned SSQP v0.3, same public asset cache and environment as earlier.
```bash
python -m training_public.terrain_optimizer_envelope_v157 --upstream ../ssqp_upstream --cache ../.asset_cache --split diagnostic --shape nine --variants native --out evidence/terrain_v157_diagnostic
python -m training_public.terrain_optimizer_envelope_v157 --upstream ../ssqp_upstream --cache ../.asset_cache --split design --shape nine --variants native static fr_reserved --out evidence/terrain_v158_design
python -m training_public.terrain_optimizer_envelope_v157 --upstream ../ssqp_upstream --cache ../.asset_cache --split test --shape nine --variants native static fr_reserved --out evidence/terrain_v159_test
python -m training_public.terrain_optimizer_envelope_v157 --upstream ../ssqp_upstream --cache ../.asset_cache --split parity --shape five --variants native static --out evidence/terrain_v159_parity
python -m training_public.terrain_optimizer_audit_v159 evidence/terrain_v157_diagnostic evidence/terrain_v158_design evidence/terrain_v159_test evidence/terrain_v159_parity
python -m unittest discover -s tests
```
