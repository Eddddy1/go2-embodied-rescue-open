# Ray-based stop/advance stall recovery v0.2 (separate calibration)

This model calibrates a bounded pause/restart controller for the corrected-frame, ray-based simulator course. Original six float32 parameters and project code are Apache-2.0. It uses the same hash-pinned BSD-3-Clause third-party frozen actor and Go2 model; no standalone locomotion weights are embedded. No robot deployment or self-righting capability is claimed. "Stop" refers to the locomotion actor's longitudinal velocity command, not motor power or physical emergency stop.

## Protocol

Sparse downward range rays, simulator pose and corrected free-joint frame are reused from `training_public/terrain_v02.py`; strict boundaries, terrain variation, 20 s horizon and fallback conditions are unchanged. Ground-truth obstacle layout is not queried by the residual. A separate asymmetric speed residual permits the nominal .7 m/s command to drop to zero during a short pause and advance at at most .95 m/s. It never commands reverse. The onset, duration, advance phase, optional tilt damping and optional yaw adjustment are selected on training trials only. On measured progress resumption the stall watchdog releases the pulse; invalid readings, flat terrain, incomplete initialization or excessive tilt restore the zero-residual frozen controller. The existing yaw/lateral feedback and torque limits remain active during a zero longitudinal command. Actual repeated physical stand-up attempts are not tested.

Candidate grids (including exact zero residual and tilt-only baseline) are declared in `training_public/terrain_recovery_v02.json`: 11 candidates × 12 training episodes, six fixed and six perturbed terrain seeds. The training objective is identical to the ray-CEM experiment (success, capped progress, fall/corridor penalties and intervention penalty). Selection uses training objective only. Fresh fixed and perturbed seeds 2811–2818 and 2821–2828 were disjoint from both v0.1 and previous v0.2 test seeds and were declared before executing candidate search. All compare the same corrected ray-native environment; only recovery command differs.

## Reproduction

```sh
python -m pip install -r requirements-residual.txt
python -m benchmark.fetch_assets
python -m training_public.terrain_recovery_v02 --output training_runs/terrain_recovery_v02
python -m training_public.terrain_recovery_v02 --checkpoint models/terrain_recovery_v02.npz --output training_runs/terrain_recovery_v02_replay
python -m unittest discover -s tests -p test_terrain_recovery_v02.py -v
```

Model contains only six bounded numeric NPZ parameters and is loaded using `allow_pickle=False`. The candidate calibration curve reports objective on training trials; the held-out report is separate.

## Results (negative generalization outcome)

| Terrain | Frozen success | Recovery success | Frozen falls | Recovery falls | Frozen stalls | Recovery stalls | Mean max X (baseline→recovery) |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed_rubble | 0/8 | 0/8 | 2 | 6 | 6 | 2 | 1.899→1.914 m |
| perturbed_rubble | 5/8 | 4/8 | 1 | 3 | 2 | 1 | 2.798→2.663 m |

Best training candidate 1: [25, 12, 25, 1, 0, 0], objective 5.753 vs baseline 2.442. Baseline train successes 3/12 and falls 3; selected training successes 7/12 and falls 1. However independent test successes decrease 5/16→4/16, and falls increase 3→9. Nominal course stalls convert into more falls rather than completion. This is evidence of train-set overfitting and insufficient recovery safety gating; pause/restart is **not recommended** as a default, even in simulation. No post-test candidate selection was performed. The corrected baseline should remain default. The fall mechanism is not resolved; gait/contact timing and slip at reacceleration are hypotheses, not proven root causes.

Raw trial receipt: `evidence/terrain_recovery_v02.json` and calibration curve `evidence/terrain_recovery_v02_learning_curve.csv`. Checkpoint SHA-256: `23feccf35a8f1204d9a667f6fc5215dd7efc5f137c8ce0670b103fdcf8ad69b5`.
