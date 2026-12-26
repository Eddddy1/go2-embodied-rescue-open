# v0.25 physics-structured residual world dynamics and actual paired response

This is a known-action native simulation model, not a reproduction of
MimicNow, an online policy intervention, or actor BPTT optimization.
v24's unstructured residual model had root-position errors worse than
persistence. v25 constrains predicted position/orientation changes by
predicted velocity integration, adds a train-fitted PD response prior, and
tests both trajectory predictions and actual causal target perturbations.
**State prediction gate passes; strict action-response gate fails.
No policy or default promotion.**

## 1. Model and train-only data

Exact v24 archive unpacked; only the original v24 **train** partition used
to fit the prior, normalization and model. 38 numeric-valid training
courses, 19,552 actual complete native controls, 19,438 four-control
windows; 123 unsafe windows. v24 validation/test are already-seen
diagnostic distributions, not new final evidence. New model frozen before
fresh collection. 1,400 supervised updates (AdamW .0008, weight decay
.0001, seed2501, 96 negative/32 positive windows when available).
Training loss .40677→.06844. No learned dynamics-generated observation
is inserted as a physical training target.

Input matches v24: 63D measured native state (qpos19, qvel18, xy body
AABB4, upright1, 4×5 foot contact/slip/nonfoot/clearance/terrain-preview
features, total nonfoot load1), 12D known absolute joint targets, 7D known
domain/third-strip geometry condition. Model MLP 82→128→128→44 SiLU:
18 velocity residuals, 4 body bound residuals, 21 foot/nonfoot residual
features and risk logit. The one-control dt=.02s update:
- Fit per-joint nonnegative, bounded effective PD coefficients on train
  only, so baseline joint velocity increment is
  kp*(target−joint_position)−kd*joint_velocity. This is a regression
  approximation to actuator/contact response, not known rigid-body
  dynamics or actual torque calculation.
- Add bounded tanh learned velocity residuals (train residual std scales).
  Derive translation and joints by trapezoid/average-velocity integration
  (constant velocity when unchanged); integrate normalized quaternion with
  average local angular velocity. Derive upright directly from quaternion.
  The exact quaternion integration kernel was tested against MuJoCo's
  mju_quatIntegrate.
- Translate body xy envelope by root displacement plus learned residual,
  enforce ordered bounds; learn contact/clearance/preview residuals with
  nonnegative load, slip and snag features. Not a certified geometry or
  contact solver, no guarantee of valid whole-body support.
- Four-step normalized state Smooth L1 (root position, joints and velocity
  emphasized) plus .20 risk BCE, max of four-step logits supervised by
  native risk in next up-to-eight controls. Risk head not a qualified
  safety screen; v25 gates concern state and physical action response.

Compare persistence, constant-velocity integrated kinematics (CV),
train-fitted semi-implicit PD prior with same kinematic integration,
previous v24 checkpoint, and new structured model. All get the same
initial observed state and actual known action sequence. Quaternion
orientation metric uses geodesic angle, invariant to sign. No future
policy actions are generated.

## 2. Fresh native heldout course prediction

10 new seeds (25000–25001, 25020–25021, 25040–25041, 25060–25061,
25080–25081), both fixed/irregular original terrains in each of nominal,
low-friction, high-mass, high-strip, combined domains. 20 actual normal-
reset courses (baseline/v18 paired matched setup and prefix), 114,451
native physical substeps, all numerically valid; peak normal force
1281.37 N, no invalid receipt. No state restore inside live courses.

Both arms 5/10 first pass, 1/10 second pass, 0/10 complete goal;
6 body exits and 1 fall each (no contacts), other failures timeout/entry
miss. This is not a route improvement claim. Native course motor and
independent geometry/force/numerical guards unchanged.

2,830 overlapping windows with all eight complete 20ms controls;
same windows for all 1/4/8 predictions. Correlated across time and
paired course prefixes, not independent physical trials.

### Root xy MAE (m)

| Model | 1 control | 4 controls | 8 controls |
|---|---:|---:|---:|
| Persistence | .002901 | .011623 | .023265 |
| Constant velocity | .000127 | .001724 | .005777 |
| PD prior | .000127 | .001724 | .005777 |
| v24 learned | .010757 | .031120 | .053129 |
| **v25 structured** | **.000091** | **.001132** | **.003768** |

### Joint MAE (rad) and orientation MAE (deg)

| Model | Joint 1 / 4 / 8 | Orientation 1 / 4 / 8 |
|---|---|---|
| Persistence | .01555 / .05855 / .10434 | .424 / 1.566 / 2.705 |
| Constant velocity | .00422 / .03874 / .11106 | .102 / 1.132 / 3.027 |
| PD prior | .00465 / .03717 / .08234 | .102 / 1.132 / 3.027 |
| v24 learned | .00759 / .02596 / .04423 | .263 / 1.000 / 1.790 |
| **v25 structured** | **.00322 / .01797 / .03354** | **.080 / .672 / 1.532** |

Fresh 160ms root xy improvement about 34.8% relative CV and 92.9%
relative v24; joint error reduces 24.2% relative v24. New state model beats
both CV and v24 in all three horizons/metrics of predeclared state gate.
This is a real measured gain over a strong kinematic baseline, not just
over persistence. Already-seen v24 heldout diagnostic also records
structured xy MAE 8-step .003815m validation / .003959m test vs CV
.005740/.006181m; these are **diagnostic only**, not fresh replications.

### Contact/swing error

Loaded/swing categories defined by initial actual foot normal load >5N /
≤5N (low-load proxy, not necessarily zero contact). Joint errors grouped
by associated leg. Contact accuracy threshold actual next load >5N.

| Model | Loaded joint MAE 1/4/8 (rad) | Low-load joint MAE 1/4/8 (rad) | Log load MAE 1/4/8 | Contact accuracy 1/4/8 |
|---|---|---|---|---|
| Persistence | .00968/.04091/.08383 | .02755/.09460/.14628 | .296/.869/1.455 | .941/.816/.686 |
| CV | .00292/.02582/.07604 | .00689/.06515/.18264 | .296/.869/1.455 | .941/.816/.686 |
| PD prior | .00364/.03146/.07681 | .00672/.04886/.09366 | .296/.869/1.455 | .941/.816/.686 |
| v24 | .00682/.02314/.04119 | .00916/.03173/.05043 | .345/.585/.673 | .956/.925/.916 |
| v25 | .00262/.01579/.03166 | .00446/.02242/.03738 | .297/.493/.564 | .960/.934/.919 |

Foot/load prediction remains imperfect. v25 one-step log-load error
is marginally worse than persistence (.297 vs .296), despite improving
longer horizons and contact classification. Full z, velocity, load,
precision/recall and domain metrics in summary JSON.

## 3. Actual native paired action-response perturbations

From fresh course recorder, at control20 then every75 controls, max five
snapshots per course, retain only windows with eight actual complete
controls. Select first currently loaded leg and first currently low-load
leg if available. For each, perturb its thigh joint target by −.04/+ .04
rad in otherwise identical saved 8-control absolute target sequence.
Same physical domain model, exact saved mjSTATE_INTEGRATION restored
and bitwise checked on each branch; original action history/command
restored. Derived measured initial state recomputed via mj_forward and
identical between minus/plus branches. No inferred or chosen test outcome
used to select target; no forced root pose beyond explicit branch
restore; these are simulation-only response probes, not live route resets.
Use actual 25/.5 PD motor, original joint and speed/effort bounds, and
2ms finite/warning, aggregate normal-force ≤10,000N, tall-contact,
body AABB and fall guards. Branches hold known measured target sequence,
not the subsequent reference controller response.

172 actual paired probes (98 loaded, 74 low-load), 344 branches,
27,520 native substeps. All complete 8 controls; zero numeric/contact/
clearance/fall branch stops; actual max total normal 418.85N. All 1376
target difference controls exactly .08rad within numerical precision, none
clipped. All 172 measured initial state pairs equal. These probes share
course/snapshot states (some paired baseline/v18 prefix duplicates),
not independent statistical trials.

Joint response = actual or predicted plus-minus target-joint position;
error = |predicted response−actual response|, not plain trajectory error.
Sign accuracy on true response magnitude >.0001rad (all172 eligible at
all horizons). Persistence/CV have zero predicted response and 0% sign
accuracy; PD prior/v24/v25 all 100% sign accuracy in these bounded probes.
Do not infer arbitrary multi-joint response or real hardware safety.

| Horizon / initial load | Actual mean absolute response (rad) | Persistence/CV response MAE | PD prior | v24 | v25 |
|---|---:|---:|---:|---:|---:|
| 1 loaded (98) | .001747 | .001747 | .001436 | .000939 | .000658 |
| 1 low-load (74) | .007732 | .007732 | .007329 | .004872 | .005784 |
| 4 loaded | .010009 | .010009 | .005966 | **.004247** | .004419 |
| 4 low-load | .036417 | .036417 | .031094 | .024284 | **.021285** |
| 8 loaded | .024717 | .024717 | .012590 | .010757 | **.008737** |
| 8 low-load | .053249 | .053249 | .037280 | .033918 | **.025890** |

v25 improves v24 in three of four *predeclared 4/8 control* response
bins, but loaded 4-control MAE .004419 rad is worse than v24 .004247 rad.
Strict response gate required lower error than persistence and v24 in
all four bins and sign accuracy ≥.65; **fails despite 100% signs**.
At 1-control low-load v25 is also worse than v24.
Root xy *response* MAE (different from absolute xy trajectory error)
improves v24, e.g. 8-control loaded .001566 vs .005422m, but low-load
.000576m slightly worse than zero-response baseline .000560m.
The new model is substantially more physically plausible, but response
magnitude on already-loaded foot remains unresolved. No claim of
validated differentiable action gradients, online screening qualification,
or BPTT control improvement. Keep default native strategy.

## 4. Reproduction and exact compact archive

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training_public.terrain_residual_world_v25 --cache .asset_cache --reference-cache .asset_cache/rough_reference_v04 --out /tmp/residual_world_v25 --workers 2
python -m training_public.terrain_residual_world_pack_v25 --source /tmp/residual_world_v25/fresh --out /tmp/residual_world_v25_packed
python -m unittest discover -s tests -p test_terrain_residual_world_v25.py
```

Model numeric NPZ `models/terrain_residual_world_v25.npz`, SHA-256
`e05b803118e09aea80ce6a6570c53901b9ddd1df2c61ca3e9dc99586749737b3`.
API `load_model(path).predict(state_batch,action_batch,condition_batch)`
→ next measured-state prediction and risk score. No actor is included.

`evidence/residual_world_v25/` contains exact fresh course array archive
(three XZ part files, compressed index and SHA/offset mapping), actual
paired state/target arrays with complete integration snapshot and action
history (two XZ files and index), summary. All individual blobs <900KB.
`terrain_residual_world_pack_v25.read_courses/read_pairs(path)` reconstruct
original NPZ bytes by SHA and return measured arrays; verified exact fresh
and paired published prediction metrics after checkpoint reload. Five
unittest checks pass (MuJoCo quaternion match, position/bound integration,
disjoint seeds, finite checkpoint, exact paired initial state/target
difference and qualification). Fresh course and branch responses are
archived, not generated from the learned model. No successful route replay
or safety claim.
