# v136–138 — decoupled planned touchdown and measured support release

## Physical scope

One original 5 cm first-strip fixture, center x=1.0 m, half-width x=0.23 m,
far edge x=1.23 m, no high boxes or other strips. Known geometry oracle,
not perception, localization, full rubble course, hardware, or a learned
policy. v135 exit target x=1.342 m; 6.72 s physical duration, command
+0.30 m/s during .6–6.0 s, terminal stage 260, 2 ms dynamics and 24 ms MPC,
horizon 20, 3 SQP/100 QP, 23.5 Nm/30 rad/s limiting, original nonfoot,
fall, numerical, body envelope, terminal rear >1.25 m, settling, and
solver guards frozen. Each matched group has byte-equal initial and
model/command contract.

v135 timing-only overlap achieved 16/16 original strict and sampled FL
whole-leg >=5 mm, but real incoming support (FL floor and RR strip top)
was first confirmed after the next pair's scheduled swing began.
Immediate planned stance at 170 (early bridge) narrowed the actual
calf/strip margin. The two events need not occur simultaneously.

## Intervention

- **overlap**: frozen v135 reference. FR/RL planned support through stages
  170–172; FL/RR swing descent, incoming planned contact and FR/RL
  departure at 173.
- **late_fixed**: preserve swing-only descent stages 170–172, announce
  incoming stance beginning 173, but keep FR/RL planned support through
  174, fixed departure 175; the next swing is compressed into remaining
  five planning stages, physical clock and terminal schedule unchanged.
- **late_confirmed**: same planned 173 incoming contact, departure at
  174 or 175 only when both incoming feet have actual intended surface
  load >1 N on at least three consecutive native samples, and the observed
  prefix minimum FL foot and all nonfoot collision geometries to strip
  is >=5 mm. Fail closed at deadline 175 otherwise. The full sampled
  window, including after departure, must still pass for qualification.

No external force, state reset, torque change, terrain smoothing, or
budget extension. The plan begins anticipating both events within its
normal horizon. This is an event-specific known-strip feasibility test.
The measurement uses each dynamics step's contact forces and post-step
kinematics; sampled distance is not a continuous swept-volume certificate.

## Design and validation

v136 8 matched groups x 3 arms, 24 actual attempts/80,640 native steps.
v137 8 **fresh** matched groups x 3 arms, 24 attempts/80,640 steps.
All three arms in both groups 8/8 original physical strict plus
full-window FL clearance. Earlier overlap had 0/8 contact-confirmed
release; both late variants 8/8. All late-confirmed releases occurred at
175 (rather than 174), with identical observed physical outcome to
late-fixed: the guard was verified against measured support but did not
need to intervene in these particular groups. No physical risks or
invalid/solver exceptions. Locked independent comparison against
frozen timing-only overlap.

## Independent v138 test

16 fresh original-domain matched pairs, 32 attempted native single-strip
rollouts / 107,520 steps; all numerical valid. The four original domains
are nominal/low friction/high mass/combined with two seeds each and both
initial poses. The exact prior physical limits are retained. Additional
5 mm reserve is calculated using **both the FL foot and four nonfoot
colliders**, every native sample in 166–179 (extended three planning
stages from v135). Native distance raw recorded with conservative positive
AABB separation where appropriate.

| Metric | Frozen overlap | Late-confirmed |
|---|---:|---:|
| Original strict local success | 16/16 | 16/16 |
| Strict + sampled full-FL margin >=5 mm | 16/16 | 16/16 |
| Strict + full sampled margin + actual incoming support at release | 0/16 | **16/16** |
| Whole FL margin median across runs, mm | 9.672 | 10.134 |
| Nonfoot minimum range, mm | 9.518–12.222 | 21.235–26.260 |
| Foot minimum range, mm | 9.439–10.037 | 9.916–10.389 |
| Minimum post-release whole margin, mm | 9.518 | 21.247 |
| Actual outgoing pair both loaded during own overlap | 576/576 | 960/960 |
| Solver flags / solves | 104/4480 | 92/4480 |
| Min terminal rear envelope, m | 1.273576 | 1.273677 |
| Median terminal peak speed, m/s | .02790 | .02885 |
| Max nonfoot force, N | 0 | 0 |

Actual incoming pair three-sample confirmation occurs at steps 2087–2089
with the old release at 2076 (22–26 ms late). With late release it occurs
at steps 2091–2099, before release at 2100 (2–18 ms reserve). All independent
late releases at stage 175, i.e. 48 ms after incoming *planned* stance.
The result directly separates solver's planned contact from measured
support and demonstrates the local mechanism under the original rubric.
It does not prove that five-stage overlap will generalize across unknown
geometry or variable speeds, or that the 2 ms reserve is sufficient on hardware.

## Explicit harder-domain extrapolation

Separate from the original four-domain qualification, same original geometry,
physical duration, motor limits, commands and guards, with friction/mass
multipliers 0.50/1, 1/1.25, and 0.50/1.25. Six matched groups (two poses
each), 18 native attempts/60,480 steps, all numerical valid.
All three arms completed all six, and all maintained the extended full-FL
sampled >=5 mm. Both late arms also had measured support at departure
6/6, vs 0/6 for overlap. Median whole margin 8.597 mm (overlap) to
9.644 mm (both late arms), lowest nonfoot separation 7.222 mm vs
17.912 mm (late-confirmed); none had nonfoot contact. The measured
decision makes an actual difference in the two high-mass-only runs:
late-confirmed releases at stage 174 (step 2088, confirmation at that
same sample), while fixed late releases at 175. Remaining four release
at 175. Outgoing both loaded through own overlap 216/216, 360/360,
336/336 samples respectively. Solver flags 32/1680, 30/1680, 33/1680,
so no evidence that the contact-aware decision improves endpoint
success or solver flags over fixed late in this small extrapolation.
Terminal speed medians .03924, .04022, .04084 m/s, all original
criteria passed. No guard rejection observed in this batch; synthetic
unit tests directly exercise deadline/margin rejection branches and are
not counted as physical experiments.

## Decision and limitations

This **qualifies the targeted first-strip FL exit event** in the frozen
four-domain local protocol, including measured support, extended sampled
margin and independent physical endpoint, with zero old successes lost.
Six harder-domain groups corroborate local feasibility. It is not a
general terrain controller: the contact event is still fixed to stages
170–175, the geometry is exact known, and only FL whole-geometry was
sampled over the bounded exit interval. All other legs' original
physical contact guards remained enabled; their complete sampled
clearance is not yet measured. No default or hardware promotion.

Next: stop repeating the same local timing. First archive all four
legs' actual whole-geometry clearance around every planned far-edge
transition in the original scene, distinguishing intended top foot
contact from unintended shank/side collision; parameterize strip
geometry and detect the transition from planned source/target support
regions rather than a fixed stage number. Verify identical behavior on
the original 5 cm strip, then explicitly test the original 9 cm shape
in an isolated local fixture (if translated to x=1.0 m, label it as
a translated fixture, not original whole-course progress). Do not claim
a general contact-aware controller based solely on FL timing.

**Total v136–138: 98 normal-origin native attempts, 329,280 actual 2 ms
dynamics steps, 98 numerical-valid, zero training gradients or complete
arbitrary courses. 16,464 actual sampled geometry positions / 82,320
distance queries, not additional dynamics steps.** All 98 strict local
physical endpoint successes; all original and extrapolated groups had
no fall, nonfoot force, solver exception, or numeric failure.
