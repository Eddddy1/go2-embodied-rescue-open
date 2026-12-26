# v0.10 learned 0.4 s body-envelope predictor
Simulation-only research candidate; no route or hardware promotion.

## Method
23 collision-enabled robot geoms are enclosed using their MuJoCo local AABBs transformed by native world geometry orientations at each 2 ms physics substep. For each held command, the two labels are the maximum left/right world-Y AABB extent relative to the root Y at the start, including the initial pose, over 20 control updates (0.4 s). This conservative box representation is not the exact swept collision surface, and finite substep sampling is not a continuous-time safety certificate. Robot pose and odometry are ideal simulator state; six downward ground rays use a known floor datum. No tall barriers or external pushes in this calibration task.

The predictor uses 58D features (45D gait proprioception, sine/cosine yaw, world planar velocity, current left/right collision AABB extent, root height and six downward ray samples), a 64-32-hidden-unit MLP (SiLU), separate train normalization and Smooth L1 loss. Random initialization, AdamW, 1,200 supervised updates on 224 windows only. No future observations in the feature vector. Two comparators: current static AABB, and current AABB with 0.4s displacement extrapolation blending measured and requested world lateral velocity. Each independently gets its maximum positive residual across the 16 independent validation episodes as an additive margin; test episodes never fit network or margins. 32 train, 16 validation and 24 test seeds; fixed/irregular families. The deterministic split produces 504 windows and 118,800 actual 2 ms substeps (including warmup). Each clearance query tests a direction and one of nine explicit budgets. Multiple queries from one window are correlated, not independent safety trials.

| Test (168 windows, 24 episodes) | Static calibrated | Kinematic calibrated | Learned calibrated |
|---|---:|---:|---:|
| Validation residual margin (m) | .18062 | .17590 | .09898 |
| Test fully covered episodes | 20/24 | 24/24 | 24/24 |
| Unsafe queries admitted / 86 | 4 | 0 | 0 |
| Safe queries admitted / 2,938 | 2,087 | 1,982 | 2,477 |
| Mean positive excess (m) | .1541 | .1687 | .0961 |

The learned calibrated estimator increases safe query admission by 495 (+24.97%) versus the calibrated kinematic baseline on the same nominal test while both have zero unsafe admissions. Its raw MAE .01784 m is worse than kinematic .01385 m; raw unsafe admissions 27 vs 45. Do not claim the learned predictor dominates every metric.

## Frozen shifted commands
A locked first shifted test (24 further seeds, 166 windows, 39,200 substeps) scales forward/lateral/yaw commands by 1.3/1.35/1.4 with caps .85/.46/1.1. No training or margin recalibration. Calibrated learned unsafe admitted 6/230 (safe 2,195), kinematic 1/230 (safe 1,820). The learned risk gate fails under shift. Coverage 17/24 vs kinematic 20/24.

After this diagnostic, declare a hard command-domain abstention rule from original generation bounds (vx <=.65, abs(vy)<=.38, abs(yaw rate)<=.8), then check on a completely separate third shifted cohort 10700–10723. Not a physical stop controller. On 166 fresh windows: learned without abstention unsafe 3/200, safe 2,262; with abstention unsafe 1/200, safe 1,348, 66 windows rejected. Kinematic calibrated unsafe 3/200, safe 1,874. The rule helps but still fails zero-unsafe criterion, and rejects many safe options. No default integration or safety guarantee.

Total 120 episodes, 836 completed prediction windows, 197,200 native substeps; 2 of 168 planned windows uncompleted on each shifted cohort after early episode termination. Dataset contains native simulated inputs and future collision-AABB labels only. The complete outputs and numeric MLP weights are public new project-generated research data; no external raw checkpoint tensors.

## Reproduce
```bash
python -m benchmark.fetch_assets
python -m training_public.terrain_envelope_v10 --output training_runs/envelope_v10
python -m training_public.terrain_envelope_v10 --stress-from training_runs/envelope_v10 --output training_runs/envelope_v10_stress
python -m training_public.terrain_envelope_v10 --stress-from training_runs/envelope_v10 --stress-seed-start 10700 --output training_runs/envelope_v10_screen
```
See [nominal report](../evidence/terrain_envelope_v10.json), [first shift](../evidence/terrain_envelope_v10_stress.json), [independent screening cohort](../evidence/terrain_envelope_v10_screen.json), [data](../datasets/envelope_v10), [weights](../models/terrain_envelope_v10.npz).
