# v0.23 failed-state corrective learning, uniform versus Thompson

**MimicNow-inspired research experiment, not a reproduction of the paper.**
This stage addresses learner-distribution failures instead of training only
on expert states. The initial direct v20 actor is known to fall. A prior
trusted frozen 235D rough-reference gait supplies actual corrective branch
targets; the v22 projected support-sequence teacher has a distinct
supported-state scope and is not treated as qualified on these dynamic
failure states. No external reference network weights are redistributed.

## Native protocol

Both arms start from the identical v20 learned direct actor. Two training
rounds use seeds 23000–23011 and 23020–23031, pairing the same seed/domain
schedule across arms (two flat, two original cycling; original fixed and
irregular represented). Flat removes raised geometry before time zero;
original preserves both tall boxes and all raised strips and uses seeded
mass .90–1.10 and friction .75–1.20 scaling. Each episode uses the normal
origin reset, then physical stand torque until actual ≥3 loaded feet,
upright>.90 and speed<.18 for four consecutive 50Hz controls; aspiration
is finite flat 0.55m or original first-gap x=1.89m, stable stop and ≥4
measured forward unload/recontact pairs. Not a complete rescue route.
No root pose changes after first physics step.

All learner transitions are measured at actual 50Hz control; every native
2ms substep checks finite qpos/qvel/qacc/ctrl, MuJoCo warnings, aggregate
actual normal contact ≤10,000N, conservative body y AABB within ±.8m and
tall-box force ≤1N. The learned direct network outputs bounded absolute
joint targets from actual 256D proprio/ray/contact/phase observation. It
does not invoke the reference actor in learned rollout/evaluation.

Periodic snapshots (8 controls, 4 near tilt/edge) capture exact
integration state and controller history from the learner itself; failed
episode snapshots are eligible. Uniform samples candidates evenly;
Thompson chooses a category from independent Beta(1,1) posteriors using
actual branch evidence, with success event defined as accepted and useful
correction (progress>.012m or upright improvement>.025). State categories
tilt, edge, stall, tracking; within selected category choose uniformly.
Each accepted branch state restoration recreates identical seeded domain,
restores exact integration state, phase, command and action history,
checks equality, and runs the reference teacher for 8 actual controls.
Derived sensor observations/contact forces recompute after mj_forward;
they are **not** claimed bitwise identical. A correction is accepted only
if all 8 controls guard-safe, minimum upright>.75, final upright>.85 and
not >.10 worse than onset, actual peak edge<.78m. Otherwise abstain and
keep actual branch data for dynamics, not imitation. Useful correction
is a sampling reward, not a route success.

Both arms receive **12 episode attempts per round, 40 branch attempts
×8 requested controls per round, 800 gradient updates per round**, the
same BC replay/mixing rule (64 base +64 safe labels, smooth L1, AdamW,
lr=.00025), starting actor and train-seed schedule. The number of accepted
labels and actual physics controls differ because risk stops and learner
episode durations differ; this is matched attempted branch budget and
gradient compute, not identical actual physical substeps. No test-driven
selection, teacher branching, resets or corrective assistance in val/test.

## Actual training and corrective-cache ablation

| Arm/round | Learner controls | Candidate snapshots | Accepted branches | Abstain | Useful branches | Safe labels | Teacher actual native substeps |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform0 | 922 | 159 | 26/40 | 14 | 21 | 208 | 3030 |
| Uniform1 | 1042 | 158 | 35/40 | 5 | 27 | 280 | 3010 |
| Thompson0 | 922 | 159 | 36/40 | 4 | 32 | 288 | 3160 |
| Thompson1 | 1482 | 207 | 40/40 | 0 | 34 | 320 | 3200 |

Both initial round0 learner rollouts identical (12 falls, .518m mean
progress). Round1 uniform falls12/12, Thompson falls11/12 +timeout1;
progress .047m vs .121m respectively. Neither learned arm solved the
training task at this budget. Thompson selects more safe correction
opportunity: accepted 76/80 vs 61/80, useful 66 vs48, safe labels608 vs488.
Its posterior favors tracking states strongly (72 tracking, 2 tilt, 6
stall draws), not uniformly the most severe failures; uniform sampled
48 tracking, 25 tilt, 7 stall. This reduces abstentions, but may sacrifice
hard-failure coverage. No claim of guaranteed sample efficiency.

Total actual dataset **5,608 transitions** (4,368 learner +1,240 teacher
branch, 56,080 native substeps; excludes ordinary support prefix), 1,096
accepted correction labels, 160 actual carried-state restorations,
48 seed/arm/round domains. Uniform 25,680 and Thompson 30,400 total
actual dataset native substeps including branch; requested branch/gradient
budgets matched, physical throughput differs. Numeric checks no warnings,
peak actual aggregate normal force 1355.21N among stored training intervals.

## Locked normal-origin evaluation

Validation seeds 23100–23111, test 23200–23215, disjoint from train; matched
flat/original scene schedule per model. Every attempt counted; no branch,
state restore or ideal pose assignment after initial normal reset.

| Split / arm | Strict success | Risks | Falls | Body exits | Timeouts | Mean net progress |
|---|---:|---:|---:|---:|---:|---:|
| Valid initial | 0/12 | 12 | 12 | 0 | 0 | .509m |
| Valid uniform | 0/12 | 12 | 11 | 1 | 0 | .511m |
| Valid Thompson | 0/12 | 4 | 3 | 1 | 8 | .377m |
| Test initial | 0/16 | 16 | 16 | 0 | 0 | .524m |
| Test uniform | 0/16 | 16 | 13 | 3 | 0 | .515m |
| Test Thompson | 0/16 | 9 | 9 | 0 | 7 | .375m |

On original geometry test, Thompson risks5/8 vs uniform8/8, flat4/8 vs8/8.
Mean progress original .350m versus initial .615m; safer behavior trades
throughput, and timeout is not success. Validation and test gates require
strict success gain and per-domain no risk regression against both initial
and uniform. Both fail (no completion). No default promotion.
All heldout episodes audited at native 2ms (140,765 substeps including
prefix), peak aggregate normal force 4477.06N, zero warning increments.
No successful learned replay; do not present partial motion as success.

## Exact transition data and checkpoints

`evidence/terrain_failure_cache_data_v23/` is the **lossless** state-pool
pack of all measured transition arrays. 5608 rows, 4708 exact-byte unique
states, 14 XZ-NPZ chunks (≤900000 bytes) totaling 5.07MB plus domain/index.
`training_public/terrain_failure_cache_pack_v23.py::unpack(path)`
reconstructs every original numeric array and validates per-array SHA-256;
test verifies all 160 branch first integration/qpos/qvel/reference history/
cmd/phase/previous action match exact on-policy learner row. Derived
contact/obs recompute after restore (first observation/contact arrays not
asserted identical).

State columns current and `next_*`: `obs` [256], `integration` [170]
float64, `qpos` [19], `qvel` [18], `reference_last,last,cmd,phase,
prev_action,foot` [4,8] (load,slip,nonfoot,clearance,ahead-rise,vx,vz,relative-x),
`body_bounds,nonfoot,upright,normal_max,peak_edge,warning_count,time`.
Transition columns `action` [12], `q_target` [12] float64, actual native
substeps, status, domain_id, seed, arm, round, episode, control, source,
branch, safe_label. Status enum in `evidence/terrain_failure_cache_v23.json.gz`;
source0 learner, source1 actual corrective branch. Whole-branch safe_label
only; unsafe data retained for model dynamics. Episode timeouts in report
(terminal horizon row otherwise running). `domains.npz` provides all
body mass/inertia, geom friction, actual terrain geom pose/size/quat,
seed and flat/original domain. Static domain join by domain_id.

Models: `models/terrain_failure_uniform_v23.npz`,
`models/terrain_failure_thompson_v23.npz`; numeric 256D actor inference via
`terrain_direct_distill_v20.load_actor`. This is unqualified diagnostic
actor only. A development-only pilot was interrupted before heldout when
train scheduling was found to assign original only odd seeds; corrected
final paired schedule before full experiment. Pilot not counted.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training_public.terrain_failure_cache_v23 --cache /path/to/dedicated_assets --reference-cache /path/to/dedicated_assets/rough_reference_v04 --output /tmp/failure_cache_v23
python -m training_public.terrain_failure_cache_pack_v23 --source /tmp/failure_cache_v23/data --output /tmp/failure_cache_v23_packed
PYTHONPATH=. python tests/test_terrain_failure_cache_v23.py
```
