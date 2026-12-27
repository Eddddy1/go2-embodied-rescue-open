# v142–144 — synchronizing contact receipts and consecutive swing continuity

## Frozen scope

Original isolated 5 cm strip, actual geometry x1.0, half width .23,
far edge 1.23 m, same 1.342 m exit hold, 6.72 s physical interval,
.6–6.0 s +.30 m/s, stage260 terminal, original plant/motor caps
23.5 Nm/30 rad/s, 2 ms dynamics, 24 ms planner, three SQP/100 QP,
all original physical/solver/terminal guards unchanged. No higher
strip, full course, hardware, learned policy, or default promotion.
The v141 event plan had occasional phase rejection during RL unloading,
with a negative exact foot distance and zero reported normal load.

## v142: contact and geometry evaluated at the same actual state

Eight fresh event-edge replay groups plus two labelled replays of the
v141 failing reference seed (guarded and fixed departure), ten actual
native attempts/32,340 steps, 7/10 strict, 3 fail-closed. All numerically
valid. For RL liftoff native steps 2820–2856, record full integration
state pre/post (including qpos/qvel/ctrl), state SHA, actual `mj_step`
contact receipt with geom IDs, signed contact dist, world position,
normal, force, active contact address, and true geometry center. Clone
each full pre/post state using `mj_setState` and verify integration state
SHA exactly, then call `mj_forward` solely for same-state contact geometry
and predicted responses. 370 actual native step receipts, 740 static
cloned state forwards and 740 exact native sphere-box queries; not
additional physical dynamics. 646,800 real all-leg distance calls.

**Important finding:** all 69 RL sampled cases with negative post-step
sphere distance and zero actual reported top normal force had a valid
top-foot contact manifold in the real integration evaluation and both
pre/post cloned same-state contact geometries. No such sample lacked
a top manifold. True integrated contact distance matched the pre-state
clone exactly (max abs error 0); post-state distance could differ by
up to 1.319 mm. In all 69 the signed foot distance was opening,
increase 0.220–1.319 mm/substep; vertical velocity positive before
and after. There is a difference between **contact geometry present**
and **load-bearing contact**: the actual force can reach zero as the
compliant top contact separates. The post clone's force is a diagnostic
predicted force, not a physically integrated load.

Do not equate that observation to physical robustness: signed overlap
can be several mm in the compliant simulation, and actual correct
surface load >1 N for three successive native samples is still required
before outgoing support release. The existing phase guard's
zero-load/negative-distance classification remains unchanged for controlled
comparison. No geometry or contact settings changed.

## v143: uninterrupted consecutive swing through existing touchdown

The previous transfer compresses following swing into five planner stages
(175→180 or 235→240) then holds landing reference for three more. Candidate
instead extends continuous swing reference through existing intended
incoming touchdown boundary+3, from prior actual/planned release to
that deadline, keeping ordinary lift/sweep/drop progression continuous.
Sources and targets are latched before upstream overwrites `landed`.
Preserve non-consecutive FL and RR exit mechanism, physical clock,
outgoing release deadline boundary+5, actual measured support and
phase-specific original criteria. No injected state/force or terrain changes.

8 fresh matched groups × 3 =24 native attempts, 73,980 actual steps,
1,479,600 native geometry calls. All numeric valid.

| Design | Frozen event-edge | Continuous fixed | Continuous measured edge |
|---|---:|---:|---:|
| Original strict physical local success | 7/8 | 8/8 | 0/8 |
| Actual incoming pair confirmations | 31/32 | 24/32 | 16/24 reached |
| Full phase joint | 7/8 | 0/8 | 0/8 |
| FR exact edge min, mm | 6.433 | 12.517 | 12.517 |
| RL exact edge min, mm | 6.659 | 13.469 | 13.824 (4 reached) |
| FR early no-top-load exact min, mm | +1.749 | -3.417 | -3.417 |
| RL early no-top-load exact min, mm | -2.190 | -3.726 | -3.557 (4 reached) |

Thus pure duration extension raises actual edge distance but worsens the
earlier liftoff criterion, and all eight ungated runs still fail to have
both RL/FR correct surface loads at last release (24/32 total).
Four guarded runs reject at FR boundary180 +5, four at RL240 +5.
No physical nonfoot/fall/side contact or numeric/solver exception.
This rejects a uniform extension as a qualified controller.

## v144: asymmetric sweep-only extension, fresh pilot

Rather than extending the entire swing uniformly, keep original
compressed .2/.2 lift and drop durations, lengthen only the horizontal
sweep by two existing planning stages, reach desired target at
boundary+2, hold one tick before the existing planned stance boundary+3.
Original physical time and deadline boundary+5 intact. Prior evidence:
continuous extension delayed real touchdown and increased early overlap.
The aim is preserving the quicker original lift/drop while widening
edge sweep margin. Predefined before fresh run; not a result from
tuning on this cohort. No altered guard.

8 fresh matched groups ×3 =24 actual attempts, 75,420 native steps,
1,508,400 true geometry queries, all numeric valid.

| Fresh pilot | Frozen event-edge | Sweep fixed | Sweep measured edge |
|---|---:|---:|---:|
| Original strict physical local success | 7/8 | 8/8 | 0/8 |
| Actual incoming pair confirmations | 31/32 | 32/32 | 20/28 reached |
| Full phase joint | 7/8 | 0/8 | 0/8 |
| FR minimum exact edge distance, mm | 6.431 | 12.099 | 12.099 |
| RL minimum exact edge distance, mm | 6.668 | 12.341 | 12.341 (6 reached) |
| FR early no-top-load exact min, mm | +1.742 | -0.525 | -0.525 |
| RL early no-top-load exact min, mm | -2.190 | -2.035 | -1.861 (6 reached) |
| Solver flags/solves | 37/2205 | 31/2240 | 31/1840 |

Sweep-fixed restores all 32 actual incoming confirmations, retains eight
strict physical successes and nearly doubles edge margin compared with
frozen event-edge. But old measured phase gate rejects all eight, two
at FR185 and six at RL245, on early liftoff negative distance/zero load,
not edge clearance or lack of measured incoming support by deadline.
Original all-leg conservative full-window criterion remains 0/8.
No real nonfoot force, side-loaded foot, fall, numeric invalid or solver
exception under any arm. Do not promote. No 9 cm run.

## Actual synchronization evidence across this batch

All 1924 recorded actual step receipts (370 diagnosis + 1554 controlled
trial receipts; some trials stop before RL) contain complete state and
contact records, with **3848 true cloned static forwards** and exact
sphere-box distance queries, not integration.
325 RL cases negative post-step signed sphere/box geometry with zero
actual top normal load; every one 325/325 had actual top manifold,
same-pre, and same-post cloned manifold, all opening signed distance
by .220–1.357 mm per substep and positive vertical velocity. 933
actual/pre matched manifold distance pairs: max error 0.0 m. 881
actual/post matched pairs: max delta 1.357 mm (state timing matters).
Worst zero-force exact post overlap -13.411 mm; loaded stance samples
can exhibit -13.685 mm actual pre overlap. This is modeled compliant
top geometry, not a claimed hardware safety certificate. Any revised
contact classifier must distinguish documented separating inboard
intended-top manifold from unplanned or still-penetrating contact,
and never treat zero load as support confirmation. Keep original
zero-load metric separately, exact edge/nonfoot thresholds unchanged.

**Next**: stop timing-only iterations. Implement a separately reported
same-state contact-resolved observation, use pre/post actual geometry
and confirmed intended-top contact manifold inboard, require signed
distance opening (positive vertical velocity), reject no-manifold
penetration/side contact/approaching or stalled negative contact.
Gather FR equivalent native receipts before extrapolating RL evidence.
Never treat zero-load manifold as actual load-bearing support. Evaluate
unchanged frozen event-edge and sweep-fixed against the contact-resolved
mode with independent paired seeds, while retaining v141 phase gate
and old conservative metric; only a physically justified result can
support later higher-strip work.

**Total v142–144: 58 actual normal-origin first-strip attempts,
181,740 native 2 ms dynamics steps, 58 numerically valid; 37 original
strict local successes and 21 fail-closed simulation stops; 3,634,800
actual all-leg geometry queries, 3,848 static cloned forward/distance
checks separately, no extra dynamics, zero gradients/full courses.**
