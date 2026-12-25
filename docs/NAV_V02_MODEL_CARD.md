# Goal-conditioned direct recurrent navigation v0.2

## What changed

v0.1 raw heading classification suffered from compounding errors in closed loop (0/18). v0.2 **learns continuous body velocity commands** (`vx, vy, yaw rate`) by recurrent behavioral cloning of the existing map-free ray teacher. It uses normalized 72-ray measurements in body and goal-aligned coordinates, relative goal bearing/distance, and last applied command. Goal-frame rotation is a sensor-coordinate transform only. A 64-unit GRU and bounded tanh regression head emit commands; auxiliary detour-side classifier is used for training only. No heuristic steering, collision mask, path search, global map, side-selection or teacher is executed by the high-level policy at evaluation. Shared command bounds (±0.55 m/s, ±0.22 m/s, ±0.8 rad/s), the 0.24 m near-goal stop, a startup ramp and frozen public low-level PPO are still used. This is learned **high-level navigation**, not an independently learned full quadruped locomotion actor or safety-certified controller.

Both checkpoints are newly trained from public data, serialized as strictly checked finite NPZ numeric tensors; use `load(...)` and `infer(...)` with the feature contract. Project code and weights Apache-2.0, third-party PPO separately fetched.

## Training and selection

- 160 new analytical layout seeds (2000–2159) × 2 randomized kinematic rollouts, 29,195 feature/command steps. Simulated kinematic approximation, not native physics.
- Native MuJoCo teacher collection: 16 train layouts (2200–2215) × 2 robot perturbation seeds (71, 82): 32 full trajectories, 4,447 labelled timesteps. Six layout validation seeds (2400–2405) × seed91: 6 episodes, 839 labelled steps. All teacher episodes reached the goal.
- Behavioral cloning: 1,400 AdamW updates, 48-frame recurrent windows, smooth L1 command loss with auxiliary side-classification CE. Samples mix analytical rollouts and actual native sensor trajectories.
- Mixed-teacher/student aggregation on 12 new development layout seeds 2300–2311 × robot seeds 121,132: 24 native episodes, 3,408 labelled timesteps, 55% teacher-action probability. 650 additional updates. All mixed episodes completed; this alone is **not** student-only performance.
- Both checkpoints selected solely by offline native validation command MAE, without test tuning. BC selected update 1400 with normalized per-axis MAE (0.02384, 0.06177, 0.06083); correction selected update 401 with (0.02183, 0.05866, 0.05834).
- Both separately reached 6/6 development rollouts on the six validation layouts with fresh robot seed 193; not counted in final tests.

## Native closed-loop final test

6 new layout seeds 2501–2506 × 3 robot seeds 701,802,903 × 4 methods = 72 native physics trials. Same sensor/odometry, corrected base-frame proprioception, low-level PPO, 32 s limit, goal tolerance 0.35 m and hard scoring for contact/fall/boundary. No input from ground-truth pose except initialized odometry and evaluation; ideal simulated body velocity and gyro, not real-world SLAM.

| Policy | Success | Contact | Timeout | Time* | Travel* |
|---|---:|---:|---:|---:|---:|
| v0.1 raw GRU | 0/18 | 14 | 4 | — | — |
| Rule teacher (same sensing) | 18/18 | 0 | 0 | 14.22 s | 4.29 m |
| **v0.2 direct BC** | **17/18** | 1 | 0 | 14.68 s | 4.41 m |
| **v0.2 direct correction** | **17/18** | 1 | 0 | 16.35 s | 4.89 m |

*Time and travel average successful trials only; methods have different successful subsets. BC contacted obstacle layout2503 seed701; correction repaired that trial but failed layout2506 seed701. Therefore DAgger-style correction has not improved aggregate success and nominal time/path worsened vs BC. Both are materially more successful than the v0.1 raw policy in this exact comparison, but neither matches the rule teacher.

Additionally, **18 pressure-test trials** on six independent layouts 2601–2606 and robot seed1009, with 35 mm Gaussian range noise and 2% random missing returns (no test tuning). Rule teacher, BC and correction each reached 6/6. These tests share the same static layout generator; no dynamic obstacle, moving-person, real-world localization or hardware claim is made.

## Reproduce

```bash
python -m pip install -r requirements-training.txt
python -m benchmark.fetch_assets
python -m training_public.nav_v02 collect --output training_runs/nav_v02
python -m training_public.nav_v02 train --output training_runs/nav_v02
python -m training_public.nav_v02 aggregate --output training_runs/nav_v02
python -m training_public.nav_v02 development --output training_runs/nav_v02
python -m training_public.nav_v02 evaluate --output training_runs/nav_v02
python -m training_public.nav_v02 stress --output training_runs/nav_v02
```

[Config](../configs/learned_nav_v02.json) · [BC checkpoint](../models/nav_v02_bc.npz) · [DAgger checkpoint](../models/nav_v02_dagger.npz) · [Collection](../evidence/nav_v02_collection.json) · [Aggregation](../evidence/nav_v02_aggregation_collection.json) · [Training curves](../evidence/nav_v02_training_curve.svg) · [72 final tests](../evidence/nav_v02_closed_loop.json) · [18 stress tests](../evidence/nav_v02_stress.json) · [Development receipt](../evidence/nav_v02_development.json).

The configuration has disjoint train/development/test groups. Single training random seed, limited scene family, ideal simulated odometry, contact failures and no external safety check mean this is still research code. Do not deploy directly on real robot.

[Actual native replay](../assets/nav_v02_demo.mp4) shows correction checkpoint on held-out layout2503 robot seed701, reached at 19.96 s; [replay receipt](../evidence/nav_v02_demo_receipt.json) matches the final evaluation. This is an illustrative replay, not an additional independent success.
