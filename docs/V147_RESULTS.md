# v145–147 — same-state contact classification and isolated 9 cm feasibility

## Scope and preserved criteria

Original 5 cm isolated first strip, known geometric oracle, center x=1,
half width .23 m, height .05 m, exit target x1.342. Same 6.72 s physical
interval, +.30 m/s during .6–6.0 s, terminal stage260, real native 2 ms,
24 ms MPC, three SQP/100 QP, original 23.5 Nm/30 rad/s motor limits and
all original physical, terminal and solver criteria. No full rescue
course, unknown perception, training, hardware or default promotion.

v144 established actual pre-state top contact distance matched the
integrated receipt, and 325 RL negative signed post-distance/zero load
samples had a true top manifold in pre/actual/post states with opening
signed distance. Zero force is not zero contact geometry. This phenomenon
is simulated compliant contact, not a hardware safety certificate.

## Contact-resolved mode: distinct observation, not altered safety margins

For every actual native step of the four-leg crossing, record exact
sphere-box distance. On the original phase guard's early inboard
negative signed distance + zero actual top load predicate, verify
actual integrated foot-vs-strip correct top manifold and independent
cloned same-state pre/post manifold, exact native/analytic signed
geometry and actual pre-distance equality. Record full integration
states and hashes; cloned forward is read-only and not actual force or
dynamics. Require planned source on top, planned swing, inboard sphere
over intended top (not trailing edge or lateral face), positive vertical
velocities, strictly opening signed distance, not side-loaded, true
manifold identity and geometric-match checks. Unknown, approaching,
non-top, stalled, and unsupported penetrating situations fail closed.
The original literal zero-load flag remains recorded. No zero-load
contact is ever counted as a supporting foot. Release still requires
both incoming feet real intended-surface loads >1 N for 3 consecutive
2 ms samples. Nonfoot ≥5 mm, exact edge foot ≥5 mm, initial FL
conservative reserve and original physical guards unchanged. The
original full-window conservative diagnostic is also retained.

## v145 design

8 fresh groups ×3 =24 native attempts, 80,220 actual integration steps,
1,604,400 genuine all-leg distance queries.
- Frozen event_edge: 7/8 strict and joint, 31/32 actual support events;
  1 confirmed separating contact still rejected by the old literal flag.
- event_resolved: 8/8 strict and corrected contact-resolved joint,
  32/32 actual support, one resolved candidate proven; old literal
  joint remains 7/8.
- sweep_resolved: 8/8 strict and corrected joint, 32/32 actual support,
  18/18 audited inboard zero-force negative geometry candidates
  accepted on all physical contact checks (16 RL, 2 FR). Old literal
  joint 0/8. FR/RL actual exact edge minimum 12.100/12.340 mm vs
  6.442/6.659 mm frozen event-edge. Both new modes preserve all old
  physical successes and no new events. Freeze sweep candidate for
  fresh original-domain test; this is not evidence that it passes the
  legacy literal rule.

## v146 fresh independent qualification

16 fresh original-domain matched groups ×2, 32 attempts / 106,680
actual native steps, 2,133,600 real distance queries. No tuning on
held-out conditions. All numerical valid in both arms.

| Metric | Frozen event-edge | Locked sweep-resolved |
|---|---:|---:|
| Original strict local physical success | 14/16 | 16/16 |
| Corrected phase/contact joint | 14/16 | **16/16** |
| Actual incoming pair confirmation | 62/64 | 64/64 |
| Original literal phase joint | 14/16 | 0/16 |
| Original conservative whole-window all-leg joint | 0/16 | 0/16 |
| Qualified same-state separating candidates | 2/2 | 36/36 |
| FR/RL minimum exact edge, mm | 6.433 / 6.654 | 12.101 / 12.340 |
| Minimum corresponding nonfoot exit FR/RL, mm | 28.941 / 34.962 | 21.895 / 33.210 |
| Solver flags / solves | 84/4410 | 73/4480 |
| Physical nonfoot force / side load / fall / numeric failure | 0 | 0 |

32 RL and 4 FR candidate samples in the new independent arm; all
matched actual and pre/post cloned top manifolds, opening and ascending
inboard, actual zero load (not used as support). Full interval
post-release audit also checked all decisions and feet. Existing
literal metric rejects the geometry despite same-state evidence;
we present this as a separate, physically precise classification, not
silent substitution of numerical margins. All 14 old successful
groups retained and 2 actual endpoint successes gained, no newly
introduced physical event. This **qualifies only the first-strip
corrected local diagnostic**. No claims about unknown or harder terrain.

Across design+test: 56 native attempts/186,900 native steps, 56
numerical valid, 53 original strict, 3 conservative fail-closed.
3,738,000 real geometry calls; 58 actual negative-zero candidate
decisions, all verified; 116 cloned static forwards and sphere
distance queries (not integration). The classifier was also tested
against synthetic absent/approaching/incorrect manifolds, edge-band
and side-contact cases; no synthetic result is counted as a physical run.

## v147: genuine 9 cm shape (isolated translated fixture)

With the corrected 5 cm joint independently qualified, test the actual
original **second strip shape** (.22 half-width ×1.2 half-y × .09 m
height), translated from x1.5 to x1.0 solely so the same physical time
budget can be used. This is not the actual second strip of a whole
course. Geometry is parameterized; exact collider preserved, no
reduction or altered friction/torque/time. Initial x1.332 exit target
merely carries over the previous 112 mm far-edge offset relative to
new far edge x1.22, not assumed feasible. Native known-geometry
oracle-region vs selected sweep-resolved, matched four domains and
reference-default pose, fresh seed per domain. Eight actual attempts,
15,816 native steps, 316,320 genuine all-leg distance calls, all numeric
valid.

**0/4 vs 0/4 real local strict success.** All eight stopped through
the original ≥12 N nonfoot guard: RL calf contacted the near vertical
edge x≈.78 m at z≈.048–.052 m while RL was still planned ground
stance and front feet already on strip. This is earlier and physically
different from last-batch 5 cm exit liftoff classification. Original
median stop root x.9523→.9740 m and median peak nonfoot
27.09→21.37 N (max113.27→31.61 N), but no complete traversal;
individual matched peaks increase on nominal and combined. Do not
promote. Stop receipt actual RL foot x minus planned ground target
.748 m ranges 18.50–25.17 mm. Next-stage predicted foot x is
5.77–9.26 mm *behind* the target; the time offset and frame-vs-sphere
distinction forbid claiming this difference is pure prediction error.

### Read-only static stance reachability from actual failure histories

24 native integration-state snapshots retained before each stop.
Verify exact integration SHA from the first/last recorded pre-stop
state of eight attempts; hold observed root (no control step) and
solve actual RL FK/IK for floor sphere center at x .748, .728,
.708, .688, observed y. Two z assumptions: nominal sphere tangent
.022 m and actual compliant center z. 16 source states ×4 targets ×2
z assumptions =128 static endpoint probes, 527 actual clone forwards,
1,280 actual geometry queries, **zero integration**.

| x target | Nominal ideal floor min nonfoot | Observed height min nonfoot |
|---|---:|---:|
| .748 m (original planned) | 19.142 mm | 16.954 mm |
| .728 m | 36.270 mm | 34.006 mm |
| .708 m | 53.156 mm | 51.149 mm |
| .688 m | 70.070 mm | 68.096 mm |

All 16/16 per cell meet sampled endpoint nonfoot clearance ≥5 mm,
nonfoot ground separation ≥0 and IK error ≤3 mm (max actual
<.905 mm). This is endpoint evidence only: original RL target is
statically feasible even at actual observed root, but physical RL
stance drifts toward entry far enough to contact calf; moving root,
loaded foot, contact dynamics and controller tracking require native
closed-loop validation. Does not justify blindly increasing exit
target (different preceding failure mechanism); does not prove a
backward replanted foot is dynamically reachable.

## Decision

The first 5 cm isolated fixture **now independently qualifies corrected
four-event contact geometry**, with strict real incoming confirmation
and no old success lost. The harder 9 cm geometry remains 0/8, despite
all real physical guard definitions. Next focus RL entry stance tracking
and whole-leg geometry under moving body: measure contact load/slip,
actual foot motion and planned vs applied tracking each native step
before stop; test structured stance tracking or clearance-aware
support replant at the existing time budget, using static feasibility
only to inform candidate, not as a claim of actual safety.
No 13 cm/whole-course/default/hardware promotion.

Total v145–147: **64 actual normal-origin local strip attempts
(56 original 5 cm +8 translated 9 cm), 202,716 true 2ms native
dynamics steps, all 64 numeric valid; 53 original strict, 3 fail-closed
contact gate and 8 actual nonfoot-contact stops; 4,054,320 actual
all-leg geometry queries, 116 clone forwards/distance calls and
527 static IK forwards/1280 IK geometry queries separately.** No
training gradient or complete course. Original public main and private
repository unchanged.
