# Go2 v0.4 — terrain locomotion and contact failure diagnosis

The high-level v0.3 navigation and support models are unchanged. This phase targets the low-level movement bottleneck; all experiments use new public/generated data or a disclosed pinned open reference, no original private archive. Simulation only.

## What actually causes the observed failures?

Replayed the 24 earlier v0.3 frozen-baseline terrain cases: 5 successes, 9 stalls, 10 falls. Native 50 Hz contact trace, normal force and projected tangential contact-point velocity of actual foot collision geoms, pose and command tracking. This is **diagnostic replay**, not a fresh holdout.

| Pre-terminal median (1 s excluding last .2 s) | Success | Stall | Fall |
|---|---:|---:|---:|
| Loaded-foot max slip (m/s) | 0.250 | 0.005 | 0.441 |
| Non-foot raised-strip force (N) | 0 | 36.1 | 50.9 |
| Longitudinal tracking deficit (m/s) | 0.270 | 0.702 | 0.681 |
| Minimum upright orientation | .987 | .954 | .750 |

Stalls exhibit load-bearing body/leg contact and static immobilization rather than persistent slip; falls exhibit higher slip and non-foot load. Observational diagnostics not causal attribution. [Trace and event receipts](../evidence/terrain_v04_contact_diagnostics.json) · [50 Hz compressed CSV](../evidence/terrain_v04_contact_traces.csv.gz).

## Cross-engine 235D terrain-scan reference

Pinned third-party Apache-2.0 Isaac Lab PhysX export, 187-ray height scanner + 48 proprio/command/history channels, explicit observation/actuator adaptation, no exact source joint metadata. Initial flat mapping screen failed strict corridor for every permutation; a separate flat-only shared world-to-body command calibration qualified on new seeds before final tests. Under the new shared command protocol (not comparable to old v0.3 course commands), paired 24-case results:

| Policy | Success | Falls | Corridor exits | Irregular success |
|---|---:|---:|---:|---:|
| Original 45D frozen baseline | 9/24 | 6 | 1 | 1/8 |
| 235D measured terrain | **15/24** | **2** | 5 | **5/8** |
| Same 235D teacher, flat-plane scan ablation | 15/24 | 4 | 1 | 2/8 |

Measured scan supports the new terrain-motion hypothesis (especially irregular courses), but adds corridor exits and perturbed falls. Reference not promoted. [Reference model card and evidence](ROUGH_REFERENCE_V04_MODEL_CARD.md).

## Learned low-level experiments — 92,160 actual PPO steps

Six newly trained PPO/BC checkpoints (three neural residual PPO candidates, two student imitation checkpoints, one full-actor PPO transfer). Matching protocols are only comparable within a row; fresh seeds differ between studies.

| Study | Held-out success (baseline → candidate) | Falls | Interpretation |
|---|---:|---:|---|
| Contact/proprio joint residual, 24,576 PPO steps | 11/18→11/18 | 4→4 | per-family fall regression; reject |
| Ray-contact joint residual, 24,576 PPO steps | 11/18→9/18 | 4→5 | reject |
| Cartesian foot-space residual, 24,576 PPO steps | **2/18→7/18** | 7→8 | stalls8→3, exits1→0; fixed falls increase |
| Direct 235D student BC and mixed correction | 8/18→0/18 each | 6→18 / 16 | low offline MAE insufficient for gait stability |
| Full 235D actor teacher-init PPO, 18,432 steps | **2/18→8/18** | **8→2** | exits0→7; prior teacher12/18 success/5 falls/0 exits |

Joint residual matched budgets compare proprio/contact and ray/contact; zero residual parity verified. Foot-space learning uses native measured per-leg contact/clearance and damped Jacobian translation into joint-target corrections; mean non-foot contact fraction .2655→.1256 and mean leg non-foot normal load 28.07→10.14 N on its paired holdout; aggregate slip slightly rises. This is promising for the observed snag mechanism, not a safe replacement. Direct student imitation uses 24 train, 6 validation and 12 mixed correction native trajectories (7,542/1,864/3,549 timestep labels); student test failed despite offline MAE ~.11 raw action. Exact warm-start full actor transfer matches ONNX initialization within 8.34e−7 and improves direct closed loop, but still fails per-family safety validation and fresh test. All comparison models are research checkpoints, no default promotion.

- [Joint residual PPO](TERRAIN_JOINT_PPO_V04_MODEL_CARD.md)
- [Foot-space PPO](TERRAIN_FOOTSPACE_V04_MODEL_CARD.md)
- [Direct student BC/correction](TERRAIN_DISTILL_V04_MODEL_CARD.md)
- [Full-actor PPO transfer](TERRAIN_TRANSFER_PPO_V04_MODEL_CARD.md)
- [Actual curves](../evidence/terrain_v04_learning_curves.svg)
- [Model downloads](../models/README.md) · [Native imitation data](../datasets/README.md)

## Limitations / next hypothesis

Prioritize contact-aware leg placement and lateral/yaw tracking while preserving fall/exit constraints, rather than further unconstrained speed residual optimization. Per-family risk gates are necessary: aggregate success/fall counts alone hide regressions. No proven physical stand-up or whole-stack deployment, no real hardware, no loose-rock dynamics validation.
