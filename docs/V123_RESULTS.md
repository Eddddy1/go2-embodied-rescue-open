# v121–123: Startup contact schedule × measured-state MPC warm start

**Flat qualification remains incomplete.** Parent
`b8e8c1661a6ec0eb3a05b239a1be5c7c2b8813df`, v120 original-plant
terminal-contact MPC. It stopped on all 80 flat tests but 8/80
failed the fixed solver-iteration gate, all with reference DEFAULT
initial joints. Early-stage flags were 175 vs 45 for DEFAULT vs
MPC nominal starting configurations. We test two distinct mechanisms
rather than interpreting the observational difference as causality.

## Design (v121)

Same original Go2 XML plant, original actual 23.5 Nm / 30 rad/s
torque-speed envelope, common geometry and complete native initial
state hash, body and joint naming, 2ms physics, 24ms MPC, two SQP
iterations and 100 QP iterations, 20-stage/.48s horizon. Same
frozen 3.6s and five target command table, .6s movement demand,
3.0s stop demand, stage 130 terminal planned full stance. Same
strict qualification: terminal .24s speed <.10, angular <.40;
steady >=50% response and upright >=.90; no fall, non-foot load
>=12N, invalid numeric or force >10000N, and at most 15/150 (10%)
max-iteration without loose-success flags. No threshold or budget
relaxed. No actual raised strip, high box, course or real robot.

Four matched development arms:

- **old** v120 terminal-contact MPC: nominal optimizer warm start,
  alternating gait beginning at time 0.
- **warm** the exact measured initial state (official
  `mpc.reinitialize(state)`, zero controls) initializes the optimizer
  only. Native physics state unchanged.
- **stance** forecast all feet in contact until the first moving gait
  boundary at stage 30 (.72s), using actual initial physical foot
  centers projected onto the known flat ground plane and base pose.
  Completed prior footholds are held, the first moving swing starts
  from the planned initial placement, after which normal trot
  continues. Does not change demand timing or terminal plan.
  Contact constraints are predictions, not locks on the real
  simulated body.
- **both** both factors. The warm-start state is not a changed plant
  start, and the contact schedule does not inject forces or change
  physics. Explicit joint offset seeds matched across arms.

Four independent design domain seeds 12100–12103 (nominal,
friction x.65, base mass/inertia x1.15, combined), two starting
poses, two commands (forward, left), 16 matched groups/64 trajectories.
The predeclared selection requires at least one gained strict
qualification, no lost qualification, no new physical-risk stop;
ties favor fewer flag events and fewer changes. Otherwise the next
independent candidate is fixed three iterations, not a relaxed guard.

| Arm | Qualified / 16 | Total flags / 2400 solves | Early .0–.6 s flags |
|---|---:|---:|---:|
| old | 13 | 215 | 54 |
| warm | 11 | 227 | 68 |
| stance | 15 | 176 | 22 |
| **both** | **16** | **161** | **14** |

Measured warm start alone actually loses two previously qualifying
runs; stance alone gains three but loses one; **both** gains three
and loses none. All four arms physically settle with no fall,
non-foot contact, numeric invalid or solver exception. Mean flag
factor interaction (both − stance − warm + old) −1.6875 events/run
on the 16 groups, a descriptive finite sample, not a guarantee
of general synergy. Early four-loaded-foot sample fraction median
.04→.96 (both). This supports the value of startup contact planning,
but does not prove that all flags are attributable to contacts.

## Locked v122 and independent v123

Selection frozen to both before validation or test. Validation four
new domain seeds 12200–12203, both poses, five commands; 40
pairs. Test eight new domain seeds 12300/12301, 12310/12311,
12320/12321, 12330/12331, both poses, five commands; 80 matched
groups. Multiple commands and poses within a seed are not
independent layouts. No learned weight update, geometry change
during motion or modified physical criterion.

| Split | Old strict | Both strict | Old pass retained | New pass | Both physical settle |
|---|---:|---:|---:|---:|---:|
| Validation (40 pairs) | 39/40 | **40/40** | 39 | 1 | 40/40 |
| Independent test (80 pairs) | 66/80 | **79/80** | 66 | 13 | 80/80 |

All paired arms physically settle with no observed physical risk.
Independent original reference DEFAULT pose 26/40→39/40;
MPC-nominal 40/40→40/40. All 80 candidates retain real four-foot
loaded support over every sampled point in final .24s. Axis
response/request median .99573→1.00015 across motion trials,
median terminal peak planar speed .00823→.00878 m/s (slight
increase, safely below threshold). No degradation of strict
old successes. Test flags by phase:

| Phase (s) | Old | Both |
|---|---:|---:|
| .0–.6 | 245 | **75** |
| .6–1.3 | 209 | 146 |
| 1.3–2.9 | 475 | 472 |
| 2.9–3.12 | 12 | 14 |
| 3.12–3.6 | 66 | 56 |
| **All / 12,000 solves** | **1007** | **763** |

The remaining failure: combined domain, seed 12331, original DEFAULT
start and forward motion. Old 18 flags, both **16/150** (one over
the fixed cutoff), actual terminal peak speed .02363 m/s, tracking
ratio 1.00792, no physical adverse event. Phase flags old [6,4,6,0,2]
vs both [1,4,10,0,1]. The remaining issue is predominantly steady
motion in this particular run, not just initial contact. Do not
relax the cutoff, discard the difficult seed or call it qualified.
Parallel timing (6 workers) p95 old 44.70→both40.76 ms; >24ms
1971→1674/12000, not comparable to embedded deadlines alone.
Additional one-worker timing: nominal and combined domains, new seeds
12280/12281, DEFAULT pose, forward/left, 4 pairs / 8 attempts
(14,400 native steps). All physically settled; strict 3/4→4/4,
flags 58→43/600, p95 wall 29.50→27.15 ms, >24 ms 64→46/600.
No other project replay running during this timing sample, but shared
host scheduling remains uncontrolled; even the improved two-iteration
controller is not assured to meet a 24 ms hard deadline.

## Native evidence and decision

| Stage | Attempts | Actual native 2ms steps |
|---|---:|---:|
| v121 design (four arms) | 64 | 115,200 |
| v122 validation (two arms) | 80 | 144,000 |
| v123 independent (two arms) | 160 | 288,000 |
| Separate serial timing | 8 | 14,400 |
| Total | **312** | **561,600** |

All 312 numerically valid, complete, and no observed fall, nonfoot
contact or solver exception; zero gradient updates, no full courses.


Prior test collection was started before stable-baselines3 installation
completed and raised import errors; rerunning after the pinned install
completed passed all 374 pre-existing tests. New archive tests verify
the two-factor matching, native budgets, fixed candidate selection
and single remaining independent failure. This is distinct from
native experiments, which used the already installed SSQP dependency
and completed normally.

Do not promote the original terrain course yet. The combined
startup and terminal contact scheme is a strong flat diagnostic,
but physical competence is not a substitute for the unchanged
solver criterion. Next isolate fixed two vs three SQP iterations
on the **same** combined start/stop plan (and preserve old two-
iteration result), no other control gain/feature/physical change.
Measure actual residual/flag timing on new independent seeds plus
serial solver-time overhead. Do not tune on failed seed 12331;
keep it only as a labeled diagnostic replay. If qualified on all
fresh flat validation and heldout groups without new physical
adverse outcomes, move to exact raised-strip geometry as an oracle
foothold plan probe, not a sensed autonomous course or deployment.
We avoid repeated command/threshold tuning. Original course
tall-box/strip, physical corridor/goal criteria and budgets remain
unmodified.

External source references: [SSQP paper](https://arxiv.org/abs/2612.38079),
[official code](https://github.com/upatras-lar/ssqp/tree/87cdbfa1991eeb8651b997b65ec46be87badccba),
[MPC documentation](https://lar.upatras.gr/ssqp/concepts/mpc/).
The official author results are independent of these tests. Pin v0.3
as in [v117](V117_RESULTS.md), no upstream source/assets vendored.

## Reproduce the native experiments

Use Python3.12, numpy2.3.5, MuJoCo3.3.7 and official ssqp==0.3
wheel, original assets and pinned upstream source checkout as in
v117/v120. No real robot interface.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmark.fetch_assets --cache .asset_cache
python -m training_public.terrain_ssqp_startup_v121 --upstream ../ssqp_upstream --cache .asset_cache --reference .asset_cache/rough_reference_v04/unitree_go2_rough/exported/policy.onnx --split design --out /tmp/startup_v123 --workers 6
for split in validation test; do
  python -m training_public.terrain_ssqp_startup_v121 --upstream ../ssqp_upstream --cache .asset_cache --reference .asset_cache/rough_reference_v04/unitree_go2_rough/exported/policy.onnx --split "$split" --candidate both --out /tmp/startup_v123 --workers 6
done
python -m training_public.terrain_ssqp_startup_v121 --upstream ../ssqp_upstream --cache .asset_cache --reference .asset_cache/rough_reference_v04/unitree_go2_rough/exported/policy.onnx --split timing --candidate both --out /tmp/startup_v123 --workers 1
python -m training_public.terrain_ssqp_startup_audit_v123 --path evidence/terrain_ssqp_startup_v123
python -m unittest discover -s tests -p test_terrain_ssqp_startup_v123.py -v
```

Archive files contain actual native pose, contact loads, solver flags,
stage gaps, elapsed solves, command hash and initial physical-state
hash. Hosted regression tests are archive checks, not live SSQP
solves.
