# v193–195 • Measured-support dwell qualifies one independent 9 cm traverse

**A stage-level advance and one strict independent local traverse, not robust 9 cm qualification.**
Continue from v189, where the exact-model residual oracle reduced FR
sphere height but still obtained 0/8 true incoming support transfers.
This study replaces costly simulated lookahead with a bounded,
measurement-gated schedule update. No additional dynamics clone search,
learning, hardware interface or default-policy promotion.

Study fixture: the original second raised strip's 9 cm shape translated
to x=1.0 for local isolation, and independent original 5 cm strip.
The original project native dynamics, 2 ms step, 24 ms SSQP plan stage,
3 SQP / 100 QP, 23.5 Nm asymmetric torque-speed envelope (30 rad/s),
the 5 mm sampled geometry proof, force/fall/body/terminal guards,
three consecutive actual >1 N vertical loads in BOTH incoming feet,
and **6.72 s total physical budget and command timeline** remain fixed.
A local plan deadline changes by exactly one 24 ms stage only after
specific evidence below. This is a schedule/contact-replanning
experiment, not a relaxation of physical acceptance or a replay of the
paper's results. Exact known simulated terrain and simulator state/contact
buffers are privileged; no sensed-map, hardware, or online state-estimation
claim.

## v193: archived actual support timing, not a simulated intervention

Read v188 development and v189 independent archived normal-origin
baseline and oracle-residual primary runs. No new integration. For the
original 8 held-out endpoint runs, all eight FR crossing decisions had
valid sampled geometry but **zero loaded FR ground samples** throughout
the transfer window, not merely insufficient load streak. The archived
sphere center at the old stage185 deadline is 23.571–30.645 mm (nominal
uncompressed sphere-floor center 22 mm), finite difference vertical
velocity over the last two native states −0.9563 to −0.8254 m/s.
Simple geometric gap / downward velocity estimates 1.64–10.47 ms
to nominal contact. It is an estimate, not an actual contact prediction:
future dynamics, load and compliant penetration change the result.
All8 had three other feet with true vertical ground or top support in
the final three native samples, without side load in that tail; the
original incoming RL leg's streak is already ≥3.

In the 8 archived oracle-residual held-out counterparts, 6 have zero
loaded FR samples, 2 have exactly one actual >1 N sample, no incoming
dual-support release. This separates absence of measured load from
unstable/too-short contact. Existing receipts do not preserve every raw
zero-load contact manifold, so we do not claim absence of every contact
geometry when the summed floor force is zero.

The four earlier development endpoint receipts (not the independent
v195 outcomes) show the same pattern: 23.570–30.664 mm,
−0.9561 to −0.8251 m/s, nominal geometric ETA 1.64–10.50 ms.
For the prospective wait, reserve the original required 3 native
samples (6 ms) from one 24 ms stage; accept the *wait* only if no
existing physical geometry failure, actual rear/other incoming support,
contiguous three-sample stable history, FR center beyond the eroded far
edge, descending when not already loaded, and ETA+6 ms ≤24 ms.
All12 endpoint archive cases satisfy this gate. Prior residual cases
also satisfy it, but the costly residual selector is **not** used in
the new primary experiments. A satisfied wait gate does not authorize
release. Actual observed support must still attain the original
three-sample threshold and all physical geometry predicates.

24 prior normal-origin runs read (12 endpoint /12 oracle selector);
no new dynamics; exact source file SHA-256 and timing samples in
evidence/terrain_v193_timing/archive_timing.json.

## v194: single preannounced local scheduling candidate

Frozen source does not alter any legacy planner, event-transfer or
v189 selector file. Scoped candidate class derives from the original
certified event transfer planner; the baseline uses the original class.
No SSQP model, PD or actuation changes.
After **actual** earlier FL crossing release, its forecasted
consecutive FR crossing announces outgoing hold until boundary+6
(original +5) before entering the new boundary. Incoming physical
target and prior swept descent reference remain from the original plan,
the next outgoing swing may be one stage shorter, not assumed feasible.
At +4 or +5 an already physically confirmed transfer can release as
before. At old +5, reservation actually becomes a wait only if measured
wait gate passes and actual support remains incomplete; otherwise
fail closed as before. For the extra stage every one of 12 measured
2 ms samples must retain the other three actual ground/top loads >1 N
without side load. At +6, release only if this additional condition,
the full sampled geometry certification (including all 12 extra
samples), and the **original two incoming ≥3 consecutive vertical
load samples** all pass. Otherwise fail closed. Other event deadlines
are untouched. No oracle score, expected contact, extrapolated foot
center or merely solver contact is substituted for the actual receipt.

Frozen trial sources SHA checked before development and both held-out
cohorts. No retuning against the independent test.
Four paired 9 cm development normal starts (19400/10/20/30,
MPC nominal posture, one per domain): actual FR support+clearance
0/4→4/4, genuine releases at stage186 (FR streaks 5/9/8/8), all
48 extra-stage physical samples satisfy three other supports. All
candidate runs also actually release the next RR crossing at235.
The next RL gate at245 rejects each candidate, so full strict endpoint
0/4 in both. Actual root x at stop median1.1029→1.5505 m (unequal
stop scopes, not a same-horizon tracking comparison). No actual
nonfoot force/falls, side-load counts remain [0,0,18,8] per arm.
Baseline 4×2220, candidate4×2940; 20,640 primary native steps total.
FR minimum exact edge 12.435→12.425 mm remains far above 5 mm.
Real solver p95 under concurrent experiment workload 44.8→33.9 ms;
these are not end-to-end stage times and neither passes 24 ms.

The newly reached **fourth RL** event is a distinct observed bottleneck:
all four candidates pass geometry; incoming FR actual load streak22,
RL streaks1/1/2/2. RL actual ground load1.06–4.17 N at old deadline,
sphere center17.26–20.24 mm (compressing compliant contact), downward
velocity about0.82 m/s. Three other feet have positive measured load
(62–106 N). Unlike earlier FR baseline, real RL load has started but
is not sustained for the actual support rule. Do not loosen it.
The v194 development and decision to freeze FR-specific scope were
recorded before v195; a future generic dwell should be independently
tested on new starts, not added after seeing held-out outcomes.

## v195 independent 9 cm: first strict local endpoint, still unreliable

8 paired normal-origin held-out groups (19500/10/20/30, both MPC nominal
and reference-default posture). Source hashes unchanged; these are fresh
seed/domain/pose trials with identical original physical command and
budget in both arms. Baseline 0/8 strict, candidate **1/8 strict**.
The candidate reaches the third RR transfer in all8. No prior successful
endpoint in the baseline is lost.

| Actual metric | Endpoint baseline | Preannounced dwell |
|---|---:|---:|
| First FL actual certified release | 8/8 | 8/8 |
| Second FR actual certified release | 0/8 | 8/8 |
| Third RR actual certified release | 0/8 (not reached) | 8/8 |
| Fourth RL actual certified release | 0/8 (not reached) | 1/8 |
| Fourth RL sampled geometry pass | not reached | 8/8 |
| Complete four releases and strict local endpoint | 0/8 | 1/8 |
| FR actual streak at decision | 0 in all8 | 5,5,9,9,7,7,8,8 |
| FR exact minimum edge clearance | 12.435 mm | 12.425 mm |
| Actual side-loaded samples FL/FR/RL/RR | 0/0/38/16 | 0/0/38/16 |
| Actual maximum nonfoot load / falls | 0 N / 0 | 0 N / 0 |
| Actual peak applied torque (same cap) | 23.086 Nm | 23.086 Nm |
| Nonconvergence flags / solves | 28/1480 | 31/1995 |
| Native root x at stop, median | 1.1027 m | 1.5506 m |

All8 reservations are made before the boundary, all8 pass measured
wait gate at185, all8 actual releases at186. Every one of the 96
extra-stage native samples preserves the actual three other supports
(three separate loaded feet with no side force >1 N), and the full
actual geometry sample check is recomputed to include the additional
12 samples. Candidate then RR at235. Same global deadline; no
extrapolated or model contact accepted as actual support.
The extra physical progress is a change in stop scope, not evidence
of better performance on matched time horizons. Candidate total
side-load counts equal baseline despite longer physical attempts;
this is not a continuous-time general safety guarantee.

Seed19530 / combined domain / MPC nominal pose is the one genuinely
strict 9 cm local endpoint: 3360 native steps in the unchanged 6.72s;
all four fresh actual releases, terminal rear edge minimum
1.273683 m >1.24 m threshold, measured terminal peak translational
speed .084170 m/s <.10 and angular speed .116546 rad/s <.40,
flags6/280, peak nonfoot0 N. This is a single independent success
out of eight, not a robust policy, not an original whole-course
crossing, and not hardware qualification.

The other7 candidates stop fail-closed at stage245 (2940 steps)
with RL certified geometry but insufficient measured load streak
(1/1/1/1/2/2/2). Their actual RL load is 1.06–4.24 N at the
decision, and still downward motion around .82 m/s. The one qualified
RL streak is exactly3 with 5.30 N. No need to invent a new cause:
the later phase is now reached and directly measured, and the
condition is near its timing boundary. Future generic dwell extension
must be evaluated independently before any claim; it is NOT performed
in v195. A one-sample relaxation would be changing physical acceptance,
not a valid solution.

All16 numerical valid, 41,700 actual native 2 ms steps.
Concurrent measured SSQP solve p95 34.93→36.93 ms; 197/1480 and
288/1995 solver calls exceed24 ms respectively. No expensive
branch selection or additional clone dynamics in this candidate.
These timings exclude plan update, so neither is a 24 ms end-to-end
real-time qualification; do not claim speedup or onboard control.

## v195 independent 5 cm retention

All8 original 5 cm pairs (19550/60/70/80, both poses) retain strict
8/8→8/8, actual supported and geometrically certified releases
32/32 per arm with all four in every run. Zero physical side loads,
nonfoot loads or falls; maximum applied motor torque23.5Nm, original
budget. All8 candidate forecasts reserve the additional stage, but
actual incoming support already passes at old +5; no extra physical
wait in any. Because the announced horizon differs, actual
trajectory hashes differ (0/8 identical); no claim of byte parity.
FR minimum exact edge12.104→12.121 mm, solver flags36→37/2240,
observed SSQP solve p95 34.59→32.49 ms (not whole-cycle timing).
16/16 numerical valid, 53,760 primary native steps.

## Complete physical and archive accounting

| Phase | Normal-origin attempts | Actual native 2 ms steps |
|---|---:|---:|
| v193 retrospective archive audit | 0 (24 historical runs read) | 0 |
| v194 9 cm development (4 pairs) | 8 | 20,640 |
| v195 9 cm independent (8 pairs) | 16 | 41,700 |
| v195 5 cm independent retention (8 pairs) | 16 | 53,760 |
| Total | 40 | 116,100 |

All40 numerical-valid; no actual nonfoot force or falls. The 9 cm
side-load samples [0,0,18,8] development and [0,0,38,16] heldout are
unchanged per arm; 5 cm all zero. 12 measured one-stage wait FR
releases across dev+heldout, 144/144 actual extra-stage samples retain
other support. 0 additional clone integrations, gradients, renders,
full original-course runs, or hardware operations. 174 geometry-only
contact-resolver clone forwards +174 distance queries, separately not
native integration. 2,322,000 ordinary all-leg native geometry
queries and 85,872 additional actual native primitive queries
(1,459,824 projection directions). Preserve compact exact per-gate
witness/feet/loads and primitive receipts, 71,520 retained gate-window
primitive queries independently recomputed from actual transforms and
axes (max error1.46e-16m); redundant post-decision proof rows omitted
from archive, full count and original all-leg tensor SHA retained.
The physical guard saw all samples. Full event receipts, actual
native dwell samples, physical command decomposition around the FR
window, solver and trajectory summaries, source hashes and audited
paired results are preserved. Six targeted tests and manifest locks;
branch-wide test/CI completion recorded separately by the assembler.

![Actual native support and endpoint results](../assets/terrain_v195_dwell.png)

## Decision and next work

Do not promote this research arm: 1/8 independent 9 cm strict is a
valuable first local endpoint and 8/8 FR/RR releases are meaningful,
but seven RL support rejects, oracle geometry/state, and uncovered
real-time budget preclude a robust default. Gate thresholds were not
relaxed. Preannouncing one stage was more useful for actual contact
confirmation than the v189 costly residual prediction; no matched
policy-to-policy claim between old v189 seeds and new seeds is made.

Next concrete study: generalize the measured-load-gated dwell rule
to the fourth consecutive crossing pair when RL has one or two
actual loads already, preserving prior stage qualification, whole
budget and actual three-sample condition. Avoid simply increasing
timeout or weakening force/geometry. Re-evaluate 9 cm independent
starts and 5 cm retention, then examine other support/clearance and
real-time solving on an actually sensed terrain model. Do not claim
new higher strip or rescue behavior from this local result.

Reference: [Terrain-Aware Whole-Body MPC for Agile Quadrupedal Locomotion](https://arxiv.org/abs/2612.38079),
[SSQP v0.3 Go2 examples](https://lar.upatras.gr/ssqp/examples/go2-walking-mpc/),
[v160–162 matched-time diagnosis](V162_RESULTS.md),
[v187–189 native-model study](V189_RESULTS.md).
Inspiration, not a paper reproduction or physical robot operation.

## Reproduce

Use same pinned SSQP v0.3 / upstream commit
87cdbfa1991eeb8651b997b65ec46be87badccba and frozen public assets;
plant() writes fixture XML, so use a writable local asset cache copy.
Export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1.

```bash
python -m training_public.terrain_touchdown_timing_v193 --design evidence/terrain_v188_design --test evidence/terrain_v189_test --out evidence/terrain_v193_timing
sha256sum -c evidence/terrain_v194_design/frozen_code_sha256.txt
python -m training_public.terrain_event_dwell_trial_v194 --upstream ../ssqp_upstream --cache CACHE --split design --out evidence/terrain_v194_design --workers 3
python -m training_public.terrain_event_dwell_trial_v194 --upstream ../ssqp_upstream --cache CACHE --split test --out evidence/terrain_v195_test --workers 3
python -m training_public.terrain_event_dwell_trial_v194 --upstream ../ssqp_upstream --cache CACHE --split parity --out evidence/terrain_v195_parity --workers 3
python -m training_public.terrain_event_dwell_audit_v195 evidence/terrain_v194_design evidence/terrain_v195_test evidence/terrain_v195_parity
python -m training_public.terrain_event_dwell_report_v195 --evidence evidence --out assets/terrain_v195_dwell.png
python -m unittest tests.test_terrain_event_dwell_v195
```
