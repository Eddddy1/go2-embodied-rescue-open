# v0.28 targeted native contact/action-response identification

Research stage inspired by the prior world-model work, not a reproduction
of MimicNow, not policy BPTT, not online intervention or hardware result.
The v25 structured world model passed fresh state prediction but narrowly
failed loaded-foot response (80ms); v28 tests whether train-only actual
paired response supervision can close that gap **without losing the state
prediction advantage**.

## Protocol

Separate fresh native train seeds 28000/28020/28040/28060/28080 (two
consecutive per domain, fixed/irregular parity), and test seeds
28200/28220/28240/28260/28280 (two consecutive per domain). Both frozen
baseline and prior v18 arms, original normal-origin course/setup and
physical collision/numerical checks. No v25 fresh heldout state used for
fitting; original v24 train-only archive reused. No model-assisted native
route actions. Native state capture includes actual known joint targets,
20ms physical transitions including terminal partial controls, and exact
mjSTATE_INTEGRATION snapshots.

Dense snapshot schedule every20 controls after control16. For each native
course, select up to three deterministic time locations in each of four
strata: initial measured leg normal force >5N (loaded) / ≤5N (low-load
proxy, not necessarily no contact), and baseline native trajectory's
actual next eight-control load-threshold transition / stable load.
Give one selection preference to the actual near-strip x 1.55–2.40m
region if available; otherwise evenly spaced chronological positions.
Choose first eligible leg within each bin. Stratum uses known native
baseline contact transitions, not future learned observation or
perturbation outcome. Baseline native action sequence held fixed, perturb
selected thigh joint target ±.04rad across eight actual controls. Restore
exact full integration state and action history for each branch, assert
integration state equality and identical recomputed initial state
between ± branches. The actual clipped target, original requested target,
joint torque-speed saturation counts, target clipping counts, actual
normal contacts, AABB edges/terminal status, state trajectory and
substeps retained. Native 2ms guards: finite state/warnings, total normal
force ≤10000N, actual tall obstacle force ≤1N, body y AABB ±.8m, fall.
Branch terminal failures retained and reported; only both complete valid
8-control branches used in paired learning/evaluation metrics. No
branch restoration in live course, only isolated training/response
experiments from carried physical state.

## Model and fit

Keep v25 base weights frozen. Zero-initialized 98→64→64→39 SiLU
contact/action correction head uses normalized 63D state, 12D absolute
joint targets, 7D physical condition, explicit target error12 and
measured contact-load gates4. Output bounded additions to 18 predicted
velocity components (root linear ±.055m/s, angular ±.16rad/s, joints
±.40rad/s), and 21 contact features; reconstruct qpos/normalized
quaternion/upright by original v25 physical integration, keep ordered
translated body AABB and nonnegative force/slip. No learned policy.
Risk logit inherited from original base and not independently qualified.

Matched compute ablation: both variants start at zero correction and
use identical batch sampling RNG seeds, 900 AdamW gradient updates,
lr=.0005, 64 v24 train 4-control windows and 32 actual complete paired
windows balanced among the four training strata at every update.
State loss includes train-only physical trajectory error and .5
v25 anchoring on original train. Both versions also get identical
individual ± branch absolute state loss. Response variant additionally
gets differential paired joint response error at 4 and 8 controls,
normalized by fixed scales .025/.045rad, plus small xy differential
error; state-only variant does not optimize differential response.
Same numbers of forward windows/gradient updates, response loss adds
gradient work, no claim of exactly equal wall-clock compute.

Freeze both before fresh test collection; predeclared primary candidate
is response head regardless of test data. Compare persistence, integrated
CV, PD prior, old v24, frozen v25 and both v28 heads. State gate requires
fresh 1/4/8 root xy, joint and orientation MAE each ≤1.05×v25 and ≤both
CV and v24; response gate requires all four loaded/low-load 4/8-control
joint response errors <v24 and sign accuracy ≥.65. Numeric validity
retained independently. No test tuning or selecting alternate primary
after results. No control or policy BPTT unless all gates qualify;
even qualification would not constitute native route success.

## Actual native data and optimization

| Split | Native courses | Native substeps | Paired probes | Complete pairs | Branch substeps | Branch terminal risks |
|---|---:|---:|---:|---:|---:|---:|
| Train | 20 | 117,849 | 240 | 240 | 38,400 | 0/480 |
| Fresh test | 20 | 104,420 | 240 | 240 | 38,400 | 0/480 |

Every course numerically valid, every pair branch completes eight native
controls. Train/test each stratified exactly60 pairs per loaded/low-load
× baseline transition/stable bin. Train actual branch peak total normal
616.16N, test 1446.39N. Train torque saturation count 6815 actuator/
2ms samples; test 2115. Train target clipping count 2660 component/
control events; test2516 (including nominal float32 near-boundary
components, not all selected thigh clipping). All actual requested and
clipped targets retained. Train1920 selected target-difference controls,
4 clipped; actual observed branch load transition 240/480. Baseline
contact-transition label is from the measured unperturbed future, not
a guarantee of transition in both perturbed branches. Exact paired
integration states restored and check passes, no measured branch risk.
These native probes are drawn from shared courses and overlapping
support windows; not independent clinical/safety trials.

Both models completed 900 actual supervised gradient updates; 19,438
v24 train four-control windows and 240 complete native train pairs used.
Matched batch schedule; response differential loss on sampled **training**
batches .15915 initial → .00889 final, state-only final .23181 (measured
but not optimized). Head initialization zero reproduces v25. No v25 fresh
test data used. Fresh heldout fixed before fit, no checkpoint selection
using test.

## Locked fresh state prediction

2,582 common complete eight-control windows, sampled every four controls.
Position/joint MAE meters/radians, quaternion angle degrees.

| Model | Root xy MAE 1/4/8 (m) | Joint MAE 1/4/8 (rad) | Orientation MAE 1/4/8 (deg) |
|---|---|---|---|
| CV | .000143/.001927/.006441 | .004565/.041962/.119695 | .118/1.265/3.286 |
| v24 | .010845/.031317/.051872 | .007974/.026763/.044716 | .280/1.073/2.006 |
| v25 | .000103/.001254/.004100 | .003354/.017861/.032543 | .087/.711/1.556 |
| State-only head | .000102/.001228/.003988 | .003345/.017646/.031744 | .089/.717/1.554 |
| **Response head** | .000104/.001294/.004320 | .003468/.018602/.032973 | .088/.724/1.620 |

The primary response head retains the v25 advantage over CV and v24
at all horizons but **strict state retention fails narrowly**: 8-control
xy .00431980m vs v25 .00410001m = **+5.36%, threshold +5%**. All
other predeclared state bins pass. No retrospective threshold relaxation
or model selection. State-only is an ablation, not substitute promotion.
Full persistence/PD prior and contact/swing metrics in summary.
Response head log foot load MAE .284/.506/.579 (1/4/8); contact accuracy
.967/.916/.902. This remains model prediction, not exact contact or
physical safety control.

## Locked fresh action-response

Actual perturbation response = plus-minus target-joint position at same
horizon, MAE compares model response magnitude with native response.
Sign accuracy 100% in v24, v25, and both v28 heads for eligible pairs
(true absolute response>.0001rad). Response head **passes all four
predeclared loaded/low-load 4/8 bins against v24** and improves v25
substantially. Persistence/CV predict zero target-dependent response.

| Horizon / initial load | n | v24 MAE (rad) | v25 MAE | State-only MAE | Response MAE |
|---|---:|---:|---:|---:|---:|
| 1 loaded |120| .001147 | .001251 | .001232 | .001015 |
| 1 low-load |120| .004864 | .005547 | .005506 | .003610 |
| 4 loaded |120| .007232 | .006971 | .006791 | **.004338** |
| 4 low-load |120| .020928 | .017605 | .017371 | **.006287** |
| 8 loaded |120| .016507 | .012714 | .012436 | **.007312** |
| 8 low-load |120| .027793 | .019106 | .019048 | **.006413** |

At 4/8 loaded, primary improves v25 about 37.8%/42.5%; low-load
64.3%/66.4%. Unlike generic state-loss head, direct paired supervision
materially improves response. Baseline contact-transition stratum
also improves:

| Horizon / load | Stable v25 → response (n=60) | Transition v25 → response (n=60) |
|---|---:|---:|
| 4 loaded | .005543→.003151 | .008398→.005525 |
| 4 low-load | .021617→.006899 | .013594→.005675 |
| 8 loaded | .010484→.005821 | .014945→.008803 |
| 8 low-load | .024231→.005952 | .013982→.006874 |

Response gains are actual independent-domain local perturbation evidence,
not proof of arbitrary multi-joint causal response, differentiable actor
gradient fidelity, stable contact-rich locomotion or full course success.
No native learned model-controlled action was executed. Numeric gate
passes (all 20 test courses numerically valid and all 480 branch probes
complete without guard/numeric stops). **State gate false, response gate
true, numeric gate true, overall qualified false. No default promotion
or policy BPTT qualification.** Native state prediction and response
remain coupled objectives; future independent experiments should
constrain long-horizon root drift while preserving local response gains,
rather than tuning the locked test or relaxing the declared gate.

## Reproduction and exact archive

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training_public.terrain_response_world_v28 --cache .asset_cache --reference-cache .asset_cache/rough_reference_v04 --out /tmp/response_world_v28 --workers 2
python -m training_public.terrain_response_world_pack_v28 --source /tmp/response_world_v28/train --out /tmp/response_world_train_packed
python -m training_public.terrain_response_world_pack_v28 --source /tmp/response_world_v28/test --out /tmp/response_world_test_packed
python -m unittest discover -s tests -p test_terrain_response_world_v28.py
```

The raw run train/test directories include actual native course NPZ/index,
pair XZ chunks and per-pair mapping. Published
`evidence/response_world_v28/{train,test}/` contains losslessly packed
course byte archives and exact pair arrays (including requested/clipped
target, saturation, integration states, states, elapsed substeps,
contact/edge outcomes); separate summary, all parts <900KB, ~6.8MB total.
`terrain_response_world_pack_v28.read_courses/read_pairs(path)` verifies
SHA for every block and entry and loads actual arrays without pickle. Native
train20/240 pair and test20/240 pair reread; all published counts and
state, response, stratum metrics reconstructed and exactly matched by
reloaded checkpoints.

Primary head `models/terrain_response_world_v28.npz` SHA256
`5c8abfd081381d3d96d0dcaa5996bab17adfde8fff391800a8509ddb26133803`;
state-only ablation `models/terrain_response_state_only_v28.npz` SHA256
`f50bb00153c6b2465a53a4d7041b50fc5ed238bee5f5b6daedaf948535768ce8`.
Both heads require existing exact v25 base checkpoint, SHA
`e05b803118e09aea80ce6a6570c53901b9ddd1df2c61ca3e9dc99586749737b3`.
`load_model(path).predict(s[N,63],a[N,12],condition[N,7])` returns
next63 and inherited risk probability; no actor. Tests cover zero-head
base parity and finite gradient with base frozen, disjoint seed groups,
numeric checkpoint and actual archive/target bounds, stratification and
declared failed overall gate. No learned policy/video success claim.
