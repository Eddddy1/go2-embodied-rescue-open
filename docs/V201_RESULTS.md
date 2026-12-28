# v199–201 · Coordinated four-foot contact reserve: two informative negative results

**No promotion.** The previous v195 FR-specific plan still has one
strict independent 9 cm local traversal; the new generic schedulers
do not improve it. The early-reserve design spends the fixed wait
budget on a newly delayed RR transfer and can prevent later RL reserve.
The refined late-risk design obtains actual incoming support and
sampled geometry at the extended deadline but loses the other
measured outgoing RR support. The extra-stage stability guard
correctly prevents release. This is real native contact evidence for
a whole-body force/timing mismatch, not a success or a reason to
relax measured support.

Research-only fixed original translated 9 cm strip shape and original
5 cm isolated strip. Keep 6.72 s total physical budget/command,
native 2 ms, SSQP stage24 ms, original 3 SQP/100 QP, signed physical
23.5 Nm/30rad/s cap, fall/nonfoot/body/terminal/solver guards, sampled
5 mm clearance certification and actual three consecutive >1 N
vertical load samples on BOTH intended incoming legs. No actuator
changes, no residual oracle or extra dynamic clone integrations.
Exact fixture geometry and native contact/state buffers are used; not
an onboard elevation-map or state-estimation solution. These experiments
only address coordinated trailing-edge crossing events, not all gait
phases on arbitrary terrain. Prior FL-specific certificate is retained.

## v199 actual four-event audit

Read actual stored v194 and v195 normal-origin traces (both arms and
all development, independent and retention groups, 40 historical runs).
In the 8 historical v195 independent FR-only candidate runs:
FL actual release8/8, FR8/8, RR8/8, fourth RL1/8; all reached sampled
geometry passes. At the old deadline, FR all8 lacks physical load
before its one-stage wait, and the seven rejected RL cases already
measure actual load but only1–2 consecutive samples. The stricter
generic rule (exact planned vertical contact surface for all other
feet, not merely combined ground+top force) admits a *wait* in those
8 FR and 7 RL archived cases. It does not claim release or future
support. FL and RR already pass the original deadline; 5 cm all four
events pass with no extra wait.

The audit evaluates the prior-stage actual measurement window at b+4,
and the old decision at b+5; actual native samples/positions, planned
surfaces and source SHA digest preserved. 0 new integrations.

## v200 A: early generic preannouncement is worse

No hardcoded leg name in scheduler activation. Forecast any crossing
event during stage b−6…b−1, provided recent contiguous3 actual samples
show the outgoing two feet on their planned support surfaces and the
preceding crossing is actually released, if any. Reserve one stage
(+5→+6), without using it until the actual +5 decision. Global budget
**max two realized extra stages** (48ms), charged only when wait
actually admitted, not the reservation. Existing physical time remains
6.72s. No wait if both incoming feet are still unsupported;
require exactly one missing, other three actual planned-surface loads
>1 N and no side at last3 samples, known intended landing patch,
current sampled geometry, descending nominal ETA+6ms ≤24ms (zero ETA
if already physically loaded). During the extra12 samples require all
three other feet remain loaded on their planned vertical surfaces,
and at +6 still require BOTH incoming 3-sample actual support and full
sampled geometry including the extra12. No third wait, no extrapolated
contact release.

Development after recovered environment: four paired nominal postures,
seeds20000/10/20/30 and four dynamics domains, original endpoint,
frozen prior v195 FR-only, and generic A. Baseline prior FR/RR4/4,
strict0/4. A first FL4/4, FR2/4, RR2/4, RL0/4; strict0/4. Actual
preannouncing already-viable events perturbs whole-body references:
nominal and low-friction consume two actual waits on FR and RR
(the third transfer previously completed at +5). Global wait budget
exhausted before RL; both fail RL without reservation. High-mass and
combined reject FR at old deadline despite reservation (no realized
wait). A waits per run [2,2,0,0], remaining [0,0,2,2], 48/48
native extra-stage other-foot stability samples in the two reached
pairs. Actual side loads [0,0,22,8] vs prior [0,0,19,8], though stop
scopes differ, no nonfoot/falls. No stage-level benefit compared with
prior; broad early reserve is not selected. 12 primary normal-origin
runs /30,960 native steps in retained A development evidence.

## v200 B: one documented pre-holdout refinement, then freeze

A failure motivated withholding the reservation until an actual late
touchdown risk is observed instead of altering all prior horizons.
At **b+4**, one stage before original +5, check exactly one actual
incoming leg remains below3 consecutive support; actual cert passes,
other3 planned surfaces stable, safe intended patch, and measured
nominal geometry gap/downward velocity imply ETA + original 6ms
support reserve + one native 2ms sampling margin **>24ms but ≤48ms**.
The extra sampling margin accounts for finite contact-sampling
discretization, not a measured collision/force guarantee. Current
support already loaded does not trigger this preannouncement.
No leg-specific activation. The fixed budget remains2 actual awaits.
At +5 admission/extra-stage measured support checks are EXACTLY the
generic A rules, no loosened thresholds. There is no reactive dwell
if unreserved and deadline missed.

This was the single pre-holdout refinement, determined solely from
development mechanism and earlier published archives: prior dev
b+4 projected FR contact ETA26.3–37.9ms, RR9.5–12.5ms,
RL17.0–20.2ms; the extra 2ms sample margin identifies the late
risk even for some shorter RL estimates. The estimate is only
admission logic. The same four development seeds were rerun with B,
not independent trials; no third design or tuning after observing
the results.

B all4 reserve only FR at b+4 and use one extra stage, no broad FL/RR
reserve. At +6 all4 obtain actual incoming support *and* sampled
clearance, FR streak8/11/9/10. However other3 support remains stable
only8/5/7/5 of the required12 samples. Actual measured outgoing RR
top force falls below1 N; other FL and RL supports remain. The
additional stage-stability condition fails and all four explicitly
stop at step2232. Actual strict endpoint0/4, FR release0/4,
side loads [0,0,19,8] match prior scope-count totals, zero observed
nonfoot/falls. Unlike A, B does not deplete the global reserve in
these runs, but it is physically unable to maintain the outgoing
load. 4 new same-seed primary B development runs /8,928 native steps.
B selected solely for one held-out *negative mechanism qualification*,
not because it beat prior development. No promotion and no third
design.

## v201 independent frozen result

8 paired fresh seeds20100/10/20/30, both MPC nominal and reference
default postures. The matched prior v195 FR-only candidate is run
again on the same new seeds; archived prior score is not the comparator.
Original endpoint dev is a separate contextual control.

| Actual outcome | Matched prior FR-only | B late-risk |
|---|---:|---:|
| Strict local 9 cm endpoint | 1/8 | 0/8 |
| First FL actual release | 8/8 | 8/8 |
| Second FR **incoming support** | 8/8 | 8/8 |
| Second FR sampled clearance | 8/8 | 8/8 |
| Second FR actual certified release | 8/8 | 0/8 |
| Third RR actual release | 8/8 | 0/8 (not reached) |
| Fourth RL actual release | 1/8 | 0/8 (not reached) |
| Stable other-three samples during actual extra stage | 96/96 | 53/96 |
| FR actual incoming streak | 5,5,9,9,8,7,8,8 | 8,8,11,11,9,9,10,10 |
| Actual side-loaded samples FL/FR/RL/RR | 0/0/37/16 | 0/0/37/16 |
| Actual nonfoot peak, falls | 0N, 0 | 0N, 0 |
| Solver flags / calls | 35/1995 | 27/1488 |

B all8 fail closed at new stage186 (2232 native steps) despite
incoming support and geometry, because other-three stability
does not pass. Actual stable sample counts8/11/5/5/7/7/5/5 out of12
per run. Every one of the 43 unstable native samples is specifically
measured outgoing RR top load ≤1N (0–0.94868 N); RR ground and side both zero in all43, so even the weaker total vertical-load rule fails. No other leg's
planned load or side predicate fails in those samples. Thus the
missing behavior is **coordinate outgoing force through the transfer**,
not simply move the FR foot earlier or defer release. Earlier
preannouncement and later one-stage replanning have different horizon
references; this does not uniquely attribute failure to a particular
optimizer variable. It isolates the actual measured failing condition
in the late candidate. Keep the stricter all-other rule.

Prior reaches three releases in all8 and strict one; same combined
MPC nominal seed class (new seed20130) passes its four actual transfers.
This is matched strict1/8→0/8 and one lost previous successful group.
Both old and new actual 23.5 Nm cap remains; one wait per run, B retains
one unused global reserve in each because it stops early.
16/16 numerical-valid, 41,796 physical 2ms steps. Concurrent-only SSQP
solve p95 63.51→60.41ms, excludes whole stage update and does not
meet24ms; different stop scopes, not speedup claim.

## v201 5 cm independent retention

Matched fresh seeds20150/60/70/80 and both poses. Eight pairs:
old prior FR-specific 8/8 strict, late-risk B 8/8 strict; all32/32
actual supported and certified releases per arm, no actual side,
nonfoot or falls. Old reserves all8 FR crossings but actually releases
at the original +5; B reserves none and realizes no waits; its two
global reserve stages remain unused in every run. Both qualify but
the preannouncement horizon and physical trajectories differ: 0/8
identical full geometry tensor hashes. Solver flags39→37/2240,
concurrent solve p95 67.15→66.01 ms, not a real-time comparison.
16/16 numerical valid /53,760 native physical steps.

## Accounting and archival provenance

| Phase | Archived normal-origin attempts | Actual native 2 ms steps |
|---|---:|---:|
| v199 historical audit (40 previous runs read) | 0 | 0 |
| v200 A development, 3 arms ×4 | 12 | 30,960 |
| v200 B development, same4 seeds | 4 | 8,928 |
| v201 frozen independent 9cm, 2 arms ×8 | 16 | 41,796 |
| v201 independent 5cm retention, 2 arms ×8 | 16 | 53,760 |
| Archived total | 48 | 135,444 |

All48 numerical valid. Zero actual nonfoot force/falls across retained
primary runs; side counts reported separately. No training gradients,
new render, original whole-course simulation or hardware operation.
0 additional dynamic clone integration; 214 geometry-only contact
resolver clone forwards +214 native distance queries, not integration.
2,708,880 ordinary all-leg native geometry queries; 97,968 performed
primitive certificate queries (1,665,456 projection directions).
82,608 retained gate-window primitive records independently recomputed
from stored native transforms (max numerical discrepancy1.67e-16 m).
All actual event geometry, loads, planned surfaces, physical torque
decompositions around event windows, full solver/trajectory summaries
and full original tensor SHA retained. Postdecision redundant geometry
samples summarized by full count, not archived twice.

Development infrastructure restarted unexpectedly after the first A
execution, losing its uncommitted raw artifacts. The 12 completed
A trial runtime output records (30,960 physical steps; exact logged
statuses/phase outcomes/side counts) were observed, but artifacts
cannot be independently recovered. The source was reconstructed
before independent testing and A explicitly rerun on the same
seeds: outcomes match earlier terminal status, stage and side-count
receipts. Only recovered and independently audited rerun enters the
48-run primary count. The earlier 12/30,960 compute is disclosed
separately, not a second valid evidence set or independent cohort.
The 40 historical v199 inputs from published v195 were re-audited;
all final source freeze files match. Six targeted tests pass.
No private data, credentials, unpublished hardware evidence or
main/default edits.

![Actual measured support and stage-release comparisons](../assets/terrain_v201_contact_coordination.png)

## Decision and next actual mechanism

Do not merge generic A or late B into default. Prior FR-only experiment
remains the stronger local research reference but is itself only
1/8 strict on this qualified independent 9 cm shape. Our earlier
archive shows RR/RL issues differ; the new native experiment exposes
outgoing RR unload in B. A reserves early enough but alters unrelated
already-valid phases and consumes two waits before needed RL reserve.
B reserves only when late physical touchdown risk predicted at +4,
but the planned 24ms horizon has already progressed toward unloading
outgoing RR. Measured incoming support becomes valid; the other
foot's force cannot be assumed preserved.

Next investigate a true coupled support-force scheduling policy:
preannounced phase horizon based on a forecast of **measured outgoing
load margin** rather than simply foot gap or one previously failing
leg. Explicit force-feasibility constraints across the planned support
handover, and test a prior-v195 four-phase trajectory with the optimizer's
contact-force predictions vs actual native loads on the outgoing pair.
Evaluate phase-local feasible planning earlier than the measured
unload, budgeted across all future crossing opportunities; require
actual three-other stability throughout any extra stage. Do not
globally extend deadlines, tune feet one-by-one, remove contact
requirements, or treat prediction as physical support. Only test a
new whole-course route after strong independent local qualification.
No such qualification here.

Reference inspiration: [Terrain-Aware Whole-Body MPC](https://arxiv.org/abs/2612.38079),
[SSQP v0.3 Go2 walking](https://lar.upatras.gr/ssqp/examples/go2-walking-mpc/),
[v195 measured-support local result](V195_RESULTS.md).
This is not paper reproduction or real hardware control.

## Reproduce

Same frozen public asset cache, native MuJoCo3.3.7 / NumPy2.3.5 /
SSQP0.3, pinned upstream source 87cdbfa1991eeb8651b997b65ec46be87badccba.
Use writable local cache copy; plant() writes fixture XML.
Set OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1.

```bash
python -m training_public.terrain_support_scheduler_v199 --design evidence/terrain_v194_design --test evidence/terrain_v195_test --parity evidence/terrain_v195_parity --out evidence/terrain_v199_audit
sha256sum -c evidence/terrain_v200_design/frozen_code_sha256.txt
python -m training_public.terrain_coordinated_trial_v200 --upstream ../ssqp_upstream201 --cache CACHE --split design --out evidence/terrain_v200_design --workers 3
python -m training_public.terrain_coordinated_trial_v200 --upstream ../ssqp_upstream201 --cache CACHE --split late_design --out evidence/terrain_v200_late_design --workers 3
python -m training_public.terrain_coordinated_trial_v200 --upstream ../ssqp_upstream201 --cache CACHE --split test --candidate late_risk --out evidence/terrain_v201_test --workers 3
python -m training_public.terrain_coordinated_trial_v200 --upstream ../ssqp_upstream201 --cache CACHE --split parity --candidate late_risk --out evidence/terrain_v201_parity --workers 3
python -m training_public.terrain_coordinated_audit_v201 evidence/terrain_v200_design evidence/terrain_v200_late_design evidence/terrain_v201_test evidence/terrain_v201_parity
python -m training_public.terrain_coordinated_report_v201 --evidence evidence --out assets/terrain_v201_contact_coordination.png
python -m unittest tests.test_terrain_coordinated_v201
```
