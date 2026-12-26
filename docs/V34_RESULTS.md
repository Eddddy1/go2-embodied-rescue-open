# v0.34 — Offline known-action candidate screening

## Scope and decision

v31 passed offline state/paired-response gates. v34 asks a narrower practical question: can that unchanged forward model rank bounded short-horizon action plans sampled from actual first-gap states better than geometry, constant velocity, or the frozen v25 model? It is **not** an online planning/controller experiment; no actor/BPTT, no training or new weights, no real robot, no risk-head certification and no default policy promotion.

The primary experiment's predeclared offline **non-regression** gate passes, with lower progress regret for v31. However, its risky plans are clustered in all-or-nothing snapshot groups: the risk top-3 score is identical for all comparators, with zero mixed-risk groups. Consequently the primary result is evidence for known-action progress ranking, **not** evidence of risk-discrimination improvement or safe online screening. A separate near-boundary diagnostic was designed after the development cohort's degeneracy to investigate this limitation; the primary is unchanged.

## Protocol

Development-only native collection: nominal 34100–01, low friction 34120–23, high mass 34140–41, high strip 34160–61, combined 34180–81; locked fresh test corresponding 34400–01, 34420–23, 34440–41, 34460–61, 34480–81. Each is a genuine original normal-origin native baseline course, with frozen gait, same original geometry, actual domain modifiers, full guard and numeric validity. No training data from prior heldouts or new heldout outcomes were used.

Snapshots are exact native integration states from first-gap positions x=.55–1.92 m, captured every 20 controls. Choose at most one per x-zone [.55,1), [1,1.4), [1.4,1.92), plus another low outer-margin state; only the current measured state and already-issued target history are used. Native numerical validity is required, current height ≥.22 m and upright ≥.75, current envelope within ±.8 m. A course can yield zero snapshots; all course records are retained.

Each group of nine plans uses **only the two previous actually issued joint targets**: extrapolate damped last-target slope clipped to ±.035 rad/control, capped at ±.10 rad from last target; then independent ±.08 rad thigh-target offsets (ramp over two controls) for each of four legs, plus no-offset nominal. The whole 8-control absolute joint-target sequence is clipped ahead of simulation to the actual joint limits. No future native trajectory, domain-specific outcome, or prediction-conditioned action is used. Each branch restores byte-exact native integration state and actual command histories before executing these known targets, with identical v28 native PD/torque-speed limit, 2 ms guards (tall-contact >1 N, physical body envelope >.8 m, fall, warnings/nonfinite/aggregate force >10k N). Partial interrupted branch controls are retained. Every plan in a snapshot shares the same actual initial measured state. The 50 Hz models see the same precomputed clipped target sequence; physics can stop early, whereas the model rolls out the complete planned horizon.

Frozen comparators: current geometry (persistence), constant-velocity kinematic prior, v25 structured predictor, v31 joint predictor. Geometry and CV are action-insensitive so ties use the predeclared nominal-first index. Prediction outputs are measured 63D state; actual condition vector includes simulator geometry and friction/mass/strip information. No risk logit used. Use only state-derived proxy risk: maximum of normalized predicted outer-edge, upright, height, signed separation from tall-box AABBs, and nonfoot-load proxy. This is conservative geometry/observed-state prediction, not a certified contact classifier. Rank highest-risk top three per group. Pick highest predicted utility = forward displacement minus .12 times positive proxy risk; stable tie by candidate index. Actual safe = complete all eight native controls without guard stop; actual useful = safe, progress ≥.02 m, actual peak edge ≤.79 m and terminal upright ≥.85. Capture = number of selected useful plans divided by groups where any useful plan exists. Progress regret = oracle best safe displacement minus selected safe displacement (zero displacement credit for unsafe selection), floored at zero and evaluated on oracle-safe groups; conditionally safe-only regret also saved.

Ranking functions/weights were fixed before native dev/test. No fitting or selection from test outcomes. All comparison scores computed on same plans and states.

## Actual data and primary locked result

| Split | Native courses | Course physical steps | Snapshot groups | Planned branches | Branch physical steps | Safe-complete / all | Exits |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev | 12/12 numeric | 70,389 | 44 | 396 | 31,068 | 387/396 | 9 |
| test | 12/12 numeric | 49,390 | 33 | 297 | 23,061 | 279/297 | 18 |

No branch numerical/contact/fall stops; all stops were real body-envelope exits. Actual total 173,908 native 2 ms steps (cohort courses plus branch steps), 693 branches. Train/development data preserved, not used to fit a model. Branch peak aggregate normal force 1,316.36 N dev / 1,405.95 N test; native torque-saturation component events 234/966, requested target clipping component events 1,764/1,431 (planned actions, including controls beyond early branch stop). Group distribution dev 8 nominal/16 low-friction/8 mass-high/4 strip-high/8 combined, test 8/9/3/8/5 respectively.

| Split/model | Top-3 risk recall | Top-3 risk precision | Safe picks | Useful picks / oracle-useful groups | Mean progress regret (m) |
|---|---:|---:|---:|---:|---:|
| dev geometry / CV | 3/9 | 3/132 | 43/44 | 41/41 | .00259095 |
| dev v25 | 3/9 | 3/132 | 43/44 | 41/41 | .00077876 |
| dev v31 | 3/9 | 3/132 | 43/44 | 41/41 | .00039395 |
| test geometry / CV | 6/18 | 6/99 | 31/33 | 28/28 | .00298113 |
| test v25 | 6/18 | 6/99 | 31/33 | 28/28 | .00131135 |
| **test v31** | 6/18 | 6/99 | 31/33 | 28/28 | **.00090033** |

v31 test progress regret is ~31.35% lower than v25 and ~69.80% lower than geometry/CV, a sub-millimetre average opportunity loss. The risk ranks are **not discriminative**: dev 43 all-safe groups and one all-risk group (34141/control356); test 31 all-safe and two all-risk (34420/control356 low friction and 34441/control316 high mass). There are **zero** mixed-risk groups. Any policy picking one plan per group would be safe in exactly 31/33 test groups. Every comparator must recover exactly 3/9 risks per all-risk group when selecting three. Thus equal 33.3% recall / 6.06% test precision is a property of the group composition, not a meaningful model risk-ranking achievement. Similarly 100% useful capture alone cannot suggest a learned safety gain.

Low-friction test: 9 groups/81 candidates, eight safe groups and one wholly unsafe group. Every comparator has eight safe and eight useful picks, same risk recall. Progress regret geometry/CV .00285278m, v25 .00050081m, v31 .00008772m (8 oracle-safe groups). This is local short-horizon progress opportunity only; not evidence that the troublesome low-friction full passage has improved.

### Predicted versus actual complete 20 ms control endpoints

Errors aggregated over complete native control endpoints (3,105 dev / 2,295 test), not partial terminal controls. These samples are correlated within snapshot and course. “Edge” is endpoint outer AABB absolute y extent, not native peak 2ms guard. “Upright” is scalar body-z orientation (dimensionless); nonfoot load is log1p N; foot load accuracy threshold >5N, not a tall-obstacle contact classifier.

| Test model | xy MAE (m) | edge MAE (m) | upright MAE | log nonfoot MAE | load accuracy |
|---|---:|---:|---:|---:|---:|
| geometry | .02035107 | .01275933 | .00485120 | .17122246 | 86.41% |
| CV | .00428069 | .00447472 | .00499262 | .17122246 | 86.41% |
| v25 | .00245668 | .00721093 | .00280321 | .22731906 | 90.15% |
| v31 | .00227653 | .00727923 | .00284842 | .28621682 | 89.71% |

v31 reduces xy endpoint error relative to v25, but edge/upright are slightly worse, nonfoot load error larger and load accuracy slightly lower. CV's endpoint edge metric is better than both learned predictors. This supports retaining direct geometric envelope/contact guards rather than substituting model-only risk prediction.

The primary's declared gate requires nonzero risk and useful options; top-k recall not below any comparator; safe/useful picks and progress regret not worse than v25; no low-friction safe/useful regressions. It passes mechanically, but that gate did not require mixed-risk groups, which is the specific experimental limitation above. No risk-head certification or route policy admission follows.

Timing recorded after model load, serial batch inference and proxy rank for 33 groups: geometry .00382 s, CV .05924 s, v25 .11140 s, v31 .24992 s. Native branch measured elapsed-time sum 9.86854 s (each recorded worker's branch restore, physical guard and state capture). These clocks have different workloads and parallelism; **no claimed wall-clock speedup**, no inclusion of asset/session/course collection or archive overhead. Timings are single-machine observations, not latency guarantees.

## Reproduction and archive

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/go2-v34-mpl
python -m training_public.terrain_plan_screen_v34 --workers 2 --out /tmp/v34_repro
python -m unittest discover -s tests -p 'test_terrain_plan_screen_v34.py' -v
```

Published exact evidence in [evidence/plan_screen_v34](../evidence/plan_screen_v34), separate dev/test folders: lossless XZ NPZ packs and SHA indexes for each native integration state, two past actions, full known requested/clipped action plan, actual per-branch state chain and elapsed native steps, force/edge/saturation/status, full original native course receipts and fixed-rank records. All groups restored and every rank, selected option, and endpoint error reproduced exactly from saved physical records and frozen checkpoints; no regenerated physics in this archive verification. Each blob <900 KB. Existing v25 and v31 checkpoints are reused unchanged. No new actor or model weights.

## Separate targeted near-boundary diagnostic

The development cohort alone revealed a degenerate all-risk group. A separately specified diagnostic changed sampling density and fixed action family to seek genuine within-group alternatives, without changing the primary experiment or reusing its heldout seeds/outcomes to choose branches:

- Fresh normal-origin seed block: nominal 34700–01, low friction 34720–23, mass-high 34740–41 (eight courses). No overlap with primary or previous model data.
- Capture every four controls at x=.20–1.92 m. Select at most one genuine eligible state in each measured outer-margin bin [0,.025), [.025,.05), [.05,.075), [.075,.10), [.10,.14) m, preferring outward measured lateral velocity and smallest margin. No later native target or outcome used. No artificial handoff initialisation.
- Same two-history damped target extrapolation and eight-control execution. Fixed nine candidate plans: nominal; ±.12 rad offsets with two-control ramp for four multi-joint directions (all hips same sign, two front thighs in phase, two rear thighs in phase, alternating hip signs). Joint target and actuator limits, actual 2ms physical guard and original rank functions unchanged.
- Eight native courses /39,828 physical steps; **7/8 numeric valid**. Nominal seed34701 generated a numerical-invalid second timeout, peak aggregate normal force 1,301,980.03 N, 8,840 steps. Its full course receipt remains in evidence, no branch state accepted from it. This numerically invalid course is not hidden or claimed safe. Seven eligible courses produce 24 groups/216 branches, 14,961 branch steps, 163 safe complete and 53 body exits. No branch numerical/contact/fall stops. Peak branch normal force672.03N, 823 torque saturation components, 1,134 planned clipping components. 1,476 complete control endpoints. Group strata: nominal2, low-friction15, mass-high7.

The new diagnostic improved sampling of boundary-risk states but yields only **one** genuinely mixed-risk group: 18 all-safe, five all-risk (45 exits), one mixed (8 exits and one safe candidate). No resampling or tuning to chase advantageous labels.

| Model | Risk top3 recall | Precision | Safe picks /24 | Useful /17 oracle | Mean progress regret (m) | Safe-choice regret (m) |
|---|---:|---:|---:|---:|---:|---:|
| geometry/CV | 18/53 | 18/72 | 18 | 15 | .00921429 | .00507290 |
| v25 | 18/53 | 18/72 | 18 | 15 | .00791408 | .00370046 |
| v31 | 18/53 | 18/72 | 18 | 16 | .00625627 | .00195056 |

The one mixed group is mass-high seed34741/control368. Actual safe candidate is index8; indices0–7 all violate native body clearance. The one safe branch progresses .08375919 m but does not meet the stricter useful-branch edge criterion. Geometry and CV select index0, v25 index1, v31 index6: **all select unsafe plans despite an actual safe alternative.** All models' top3 risks contain three of the eight unsafe plans and none ranks the safe plan as top-risk. This is not evidence of discovering the safe action or of a trustworthy risk-ranking policy; the result is explicitly negative. v31 captures one additional useful group elsewhere; mean progress regret reduces ~20.95% relative to v25, but this cannot compensate for missing the only mixed-risk safe plan.

Low-friction diagnostic: 15 groups, every comparator selects 12 safe plans; v31 12 useful vs11 for others, regret .00206611m vs v25 .00381711m and geometry/CV .00503799m across oracle-safe groups. No full route policy was evaluated. Supplemental native course eligibility failure and mixed-risk unsafe miss prevent stronger qualification. The main weak gate result is retained independently; no model-based control promotion.

Additional 54,789 physical steps, total v34 across primary and boundary 32 native courses /31 valid, 909 actual plans, 228,697 physical steps. All numeric-invalid generating course receipts retained; derived branches from that invalid course refused.

```bash
python -m training_public.terrain_plan_screen_boundary_v34 --workers 2 --out /tmp/v34_boundary_repro
python -m unittest discover -s tests -p 'test_terrain_plan_screen_boundary_v34.py' -v
```

Exact supplementary evidence in [evidence/plan_screen_boundary_v34](../evidence/plan_screen_boundary_v34), same hash-verified lossless pack format. All 24 groups reloaded and every rank and endpoint metric reproduced exactly. Primary and supplementary data/summary are separate; no overwrite of original primary gate. No model updates or controller admission.
