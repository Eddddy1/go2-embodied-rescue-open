# v187–189 • Native-model correction, actual touchdown support, and terrain-controller retention

**No new default or real-robot capability.** The earlier 9 cm local strip
remains a strict endpoint failure. We identified an *exact-simulator-oracle*
prediction tool which is accurate on archived 24 ms intervals, then tested
one frozen bounded local residual selector. It consistently brought the
FR foot closer to the ground without new actual nonfoot contact in the
9 cm test, but did not confirm the incoming pair's required load.
The independent 5 cm retention and separate legacy parity are reported
below. Nothing here is a reproduction of a paper's physical Go2 result.

This study uses the original project plant, including real simulated contacts,
in the known 9 cm original second-strip shape translated to x=1.0 for
isolation, and the original 5 cm local strip. The 6.72 s deadline, 2 ms
native step, 24 ms SSQP stage, 3 SQP/100 QP, 23.5 Nm/30 rad/s actual
asymmetric speed-dependent torque envelope, geometry certificates, fall,
nonfoot, terminal and actual incoming support checks are unchanged.
The local research arms know exact simulated fixture geometry, body/joint
state and native dynamics. They do **not** use an online elevation map, noisy
state estimates, actual hardware observations or any deployment interface.

## v187: same-start, same-horizon comparison

The signed passive torque hypothesis followed directly from v162: actual
native solver buffers contained -2*v Nms/rad for all twelve joints, while
the upstream *MuJoCo proxy* XML used damping .1. This is not proof that
SSQP's internal Pinocchio model implemented .1. We used the two declared
values in the same original physical simulation model (only in short clone
forecasts, never modifying a primary evaluation plant).

Predeclared stages 181 and 182 from v160; v161 development archive and v162
independent archive, 8 normal-origin stored runs in each, two complete 24 ms
stage receipts per run. Reconstructed initial world-frame base linear
velocity and quaternion from archived measured SSQP convention; used actual
unclipped measured joints and verified original model/fixture/initial hashes.
The archived applied-torque replay branch uses future logged controls only
as a diagnostic. Other predictions use only the same archived initial state,
its already-computed FF and endpoint feedback targets; no future measured
substep command. All twelve applied samples are independently reconstructed
from FF, exact feedback and the asymmetric physical cap, and recorded
passive and actuator solver buffers verified against the signed relations.
No extra passive force is added: MuJoCo accounts for its own damping.

Every branch starts from the same stage state. We cannot reconstruct the
unrecorded early-stage warm-start buffer, but start a fresh MjData; the
native branch reproduced the archived result to roundoff in this explicit
simulation. This is an expected oracle-consistency check, **not** a claim of
learned dynamics identification or a predictive real-robot model.

| Held-out 16 stages, median error | FR calf end velocity (rad/s) | All joint v RMSE (rad/s) | FR sphere z (mm) |
|---|---:|---:|---:|
| Frozen SSQP archived next state | 17.3797 | 5.7781 | not a same-frame sphere prediction |
| Same-plant PD, proxy damping .1 and real speed cap | 14.5752 | 4.8300 | 28.3229 |
| Same-plant PD, actual damping 2 and real speed cap | 9.10e-14 | 1.96e-12 | 1.64e-12 |
| Same-plant PD, actual damping 2 and static torque clip only | .379815 | .110174 | .638660 |
| Native actual receipt replay, damping 2 | 1.83e-13 | 2.00e-12 | 1.67e-12 |

Both dev and held-out 16/16 stage comparisons improve FR velocity error
relative to the proxy damping and archived SSQP state. Gate fixed before
evaluation: sample count 16, at least 12 wins, median FR error less than
half both comparisons, median z error <2 mm and no warnings. Both pass.
The error separation tests the value of the specific model mismatch under
the same simulator and commanded actions; it does not isolate all reasons
that the original whole-body optimizer fails to cross the taller strip.
A static-only cap also changes the realized end state despite correct
damping; it is a diagnostic clone, never executed as primary control.

v187 accounting: 16 historical runs read, 32 matched-time stage pairs,
384 archived native receipt samples, **1,536 new short clone integration
steps** (4 branches ×32 stages ×12), no new normal-origin primary run.
The replay buffers, source SHA-256, commands, forces and separate
prediction results are archived in evidence/terrain_v187_damping.

## v188: one frozen local correction

Inspired by the paper's joint dynamics/contact constraints and measured
contact timing, but not a full SSQP/OCP implementation. After the first
actually approved trailing-edge transfer, when the next FR target lies on
the far side of the strip and the current actual sphere has cleared the
eroded x edge, the selector considers a short residual even if the nominal
schedule declares stance but measured support is absent. It may only
intervene between boundary-2 and boundary+4; original fail-closed release
checks at +4/+5 are unchanged.

Each active stage uses a true simulation clone from the actual complete
integration state and exact known plant parameters. Compare 11 fixed
candidates: zero, ±2 Nm per individual FR joint, and four coupled
thigh/calf directions bounded to 2 Nm L2 norm. Each runs 12 native 2 ms
steps using the baseline FF + endpoint PD law and the same speed-aware
physical cap at the forecast state. No residual is written to another
leg. The selection pays a lateral deviation and residual cost and seeks
physical FR sphere center tracking of 22 mm ground contact (or predicted
three consecutive >1 N contact samples). It rejects forecast candidates
with inadequate sampled FR edge/nonfoot geometry (<5 mm), new nonfoot
force/side counts, deterioration in the other incoming foot's load streak,
loss of predicted FR streak, or instability. Minimum estimated gain
0.5 mm. Real primary guard independently checks actual native physical
support, clearance, stability and terminal state. A predicted contact is
never substituted for measured support.

Development frozen before any dev run, hashes independently copied into
v189 folders. No retuning after outcomes. Four paired 9 cm normal starts
(one nominal posture per dynamics domain): source seed 18800/10/20/30.
8/8 numerical valid, 17,760 physical steps. All four candidate z values
improved 2.656–5.397 mm, median 26.845→22.642 mm, but actual FR pair
support remained 0/4 (one contact sample in one low-friction case).
No actual nonfoot force or falls, unchanged side loads [0,0,19,8] per arm.
Both FL release and FR clearance 4/4, full strict endpoint 0/4 each.
19 active forecast stages, 13 selected nonzero, 2,508 short clone steps;
all19 selection windows exceeded 24 ms, p95 1.094 s.

## v189: frozen independent validation, not used for design

Nine-centimetre held-out normal-origin starts (seed 18900/10/20/30, both
MPC nominal and reference default posture), tested all 8 pairs. The
physical source and chosen research controller hashes were not changed.

| Actual independent metric, 9 cm | Original endpoint | Oracle local selector |
|---|---:|---:|
| strict local endpoint | 0/8 | 0/8 |
| first FL actual support release | 8/8 | 8/8 |
| second FR sampled clearance | 8/8 | 8/8 |
| second FR dual-support admission | 0/8 | 0/8 |
| final FR sphere z median | 26.839 mm | 22.643 mm |
| FR minimum exact strip edge | 12.435 mm | 12.435 mm |
| FR measured load streaks at reject | 0 in all8 | 1 sample in two, 0 in six |
| actual side-loaded samples FL/FR/RL/RR | 0/0/38/16 | 0/0/38/16 |
| actual max nonfoot load, falls | 0 N, 0 | 0 N, 0 |
| actual maximum applied torque | 23.5 Nm | 23.5 Nm |
| nonconvergence flags / solves | 31/1480 | 31/1480 |

All8 FR sphere z reductions: 2.656–5.396 mm. The selector got the foot
closer to the physically appropriate contact center and preserves sampled
certificate in these cases; it did not attain the measured 3-consecutive
incoming load criterion. All16 primary runs stop fail-closed at stage185,
step2220. There are still real side loads at other legs: not proof of
general risk-free behaviour. 38 active forecast stages, 26 selected
nonzero; 5,016 separate clone dynamics steps and 20,064 clone primitive
queries. P95 selection wall time 1.415 s, 38/38 above the 24ms planning
period. Concurrent baseline SSQP solve timing is also not real-time
qualified (p95 46.54 ms vs selector-arm SSQP 42.13 ms, excludes selector
computation). The selected forecast at the same exact simulation state
matches actual sphere z to roundoff (<5.56e-17 m); this deliberately
privileged oracle result is not transferable to real sensors/dynamics.

## v189: 5 cm retention and exact legacy no-options diagnostic

All 8 independent original 5 cm normal-origin pairs (seeds
18950/60/70/80, both poses) finish and meet the original strict endpoint
8/8→8/8, four actual supports in all8, 32/32 actual support and certified
event releases per arm, 0 observed side load samples, 0 N nonfoot force,
0 falls, physical cap 23.5 Nm. Minimum FR exact edge remains 12.101 mm;
solver flags 36/2240 both. All eight trajectories differ from baseline,
so this is retention, not byte-identical trajectory parity. The FR ground
load streaks at the second decision 9–10→11–12 samples; true plant
compliant contact is already achieved in both and the lower center height
(~0.25–0.89 mm difference) is not itself a better or safer outcome.
32 active forecast stages, 24 selected nonzero, 4,224 short clone steps;
selection p95 1.099 s, all32/32 >24 ms. No deployment qualification.

Separate legacy regression using the frozen parent's original source
SHA-256 4816cf8e9c3457a527205b191407f04bd2bd8365dc737ee5777b2fc3c015c313
against current source, **no options supplied**, same normal origin seed
18990. Result JSON is byte-stable after excluding only solver wall-clock
seconds; shared stable SHA-256
5006daaceffe0395861ed502a770692ed55a4ffac760d1355a01ea36665373b3.
Both are numerical-valid and both stop identically on native nonfoot
contact at step2067, peak 104.585 N. This is a negative legacy-behavior
parity check only. It is not counted in the strict qualification
cohorts, and not a claim legacy behavior is safe.
No selector data or options keys in either no-options result.

## Complete accounting

| Operation | Actual normal-origin attempts | Native 2 ms primary steps | Clone integration steps |
|---|---:|---:|---:|
| v187 same-state historical receipt analysis | 0 (16 historical runs used) | 0 | 1,536 |
| v188 9 cm development (4 pairs) | 8 | 17,760 | 2,508 |
| v189 9 cm independent (8 pairs) | 16 | 35,520 | 5,016 |
| v189 5 cm independent retention (8 pairs) | 16 | 53,760 | 4,224 |
| Research subtotal (v187 plus primary cohorts) | 40 | 107,040 | 13,284 |
| Separate legacy negative parity | 2 | 4,134 | 0 |
| All new native integrations | 42 | 111,174 | 13,284 |

All 42 numerical-valid. The 40 primary matched runs have zero actual
nonfoot force/falls; the two separate legacy diagnostics each experience
the same unsafe contact. Total native integration steps 124,458, excluding
84 actual-geometry contact-resolver clone forwards and 84 native distance
queries (not dynamic integration). No additional render, original
whole-course run, training gradients, or real-robot test. The 40 primary
runs yield 2,140,800 ordinary all-leg native geometry queries and 69,504
additional native primitive queries (1,181,568 projection directions).
Recomputed every archived actual convex certificate from primitive
transforms and axes; max numerical discrepancy 1.67e-16 m.
The candidate 89 active-stage forecasts evaluate 979 short branches
(11 per stage), 11,748 integration steps (included above), 46,992
forecast primitive queries, 798,864 projection directions.
63 active-stage nonzero decisions (13+26+24); the remaining 26
use zero residual. All89 selection windows exceed 24 ms. Report these
separately from primary physical episodes and do not claim online timing.

Archive format: actual full trajectory tensor and load/feet SHA, exact
stored native witness/loads/feet slices for every complete actual transfer
window, all actual primitive proof receipts (including non-gate samples),
solver status/time and trajectory rows, and torque receipts from stages
174–185, with forecast alternatives and chosen branch data. The audit
independently recomputes actual support streaks, geometric proof, physical
cap and residual decomposition from the archived receipts. The v187
analysis and archive-only chart use no additional primary run.
Six new targeted tests pass. The root may run additional full-suite
validation when assembling the research branch.

![Archive-only held-out results](../assets/terrain_v189_dynamics_touchdown.png)

## Decision, limits, and next experiment

**Do not promote** the oracle residual selector or rewrite default policies.
It advances a diagnostic causal chain (model error → physically better
descent), not endpoint qualification. The held-out 9 cm support result
is unchanged at 0/8, despite better z and preserved sampled clearance.
Some low-friction starts contact once before the real deadline; the
normal/high-mass starts still have 0 consecutive incoming load samples.
Future work should not simply increase residual authority or loosen
the three-sample admission. Next technically meaningful step: incorporate
the correct modeled passive damping and signed torque-speed envelope
inside a feasible whole-body contact/trajectory solver (rather than
sampling around an infeasible endpoint), measure actuator headroom and
contact timing under a matched state, and plan achievable descent
before entering the transfer window. Use a proper local elevation-map
measurement model and uncertainty only after the fixed-geometry
qualification. Compare an independently locked 9 cm cohort with the
same support/clearance rules and 5 cm regression. The local exact-model
search is far over timing budget, so investigate analytic/vectorized
prediction constraints before any runtime system.

References (inspiration only):
- [Terrain-Aware Whole-Body MPC for Agile Quadrupedal Locomotion](https://arxiv.org/abs/2612.38079).
- [SSQP v0.3 source](https://github.com/upatras-lar/ssqp/tree/v0.3);
  [Go2 Walking example](https://lar.upatras.gr/ssqp/examples/go2-walking-mpc/).
- [v160–162 prior diagnosis](V162_RESULTS.md) and [v157–159 limit audit](V159_RESULTS.md).

## Reproduction

Use the same pinned public assets and SSQP v0.3 as v162; use a writable
local cache copy because plant() writes a deterministic fixture XML.
Upstream source exact commit 87cdbfa1991eeb8651b997b65ec46be87badccba
and the existing four source digests verified by load_example.
Set OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1.

```bash
python -m training_public.terrain_damping_diagnostic_v187 --cache CACHE --design evidence/terrain_v161_design --test evidence/terrain_v162_test --out evidence/terrain_v187_damping
sha256sum -c evidence/terrain_v188_design/frozen_code_sha256.txt
python -m training_public.terrain_local_selector_trial_v188 --upstream ../ssqp_upstream --cache CACHE --split design --out evidence/terrain_v188_design --workers 3
python -m training_public.terrain_local_selector_trial_v188 --upstream ../ssqp_upstream --cache CACHE --split test --out evidence/terrain_v189_test --workers 3
python -m training_public.terrain_local_selector_trial_v188 --upstream ../ssqp_upstream --cache CACHE --split parity --out evidence/terrain_v189_parity --workers 3
python -m training_public.terrain_local_selector_audit_v189 evidence/terrain_v188_design evidence/terrain_v189_test evidence/terrain_v189_parity
git show c28cf3c4b0699891c54c55591a6078b264b0e736:training_public/terrain_ssqp_strip_v127.py > /tmp/strip_legacy_v187.py
python -m training_public.terrain_selector_legacy_parity_v189 --legacy_source /tmp/strip_legacy_v187.py --upstream ../ssqp_upstream --cache CACHE --out evidence/terrain_v189_legacy/legacy_parity.json
python -m training_public.terrain_local_selector_report_v189 --evidence evidence --out assets/terrain_v189_dynamics_touchdown.png
python -m unittest tests.test_terrain_local_selector_v189
```
