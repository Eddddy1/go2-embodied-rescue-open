# Goal-conditioned recurrent navigation v0.1

## Model and intended use

Project-trained high-level navigation GRU. It consumes a 75-value vector: 72 range rays (0–4 m) and the goal vector in the estimated body frame plus normalized goal distance. A 64-value recurrent memory predicts a 24-bin local heading distribution. The checkpoint contains only numerical arrays, strictly loaded with `allow_pickle=False`; it contains no third-party policy or private competition data. The locomotion backend remains the separately licensed public PPO model pinned in the asset manifest.

The recommended **hybrid** controller uses the learned distribution to select a detour side and scores intermediate headings; a deterministic ray-clearance check, side-commitment hysteresis and direct goal tracking are shared with the heuristic baseline. It does not load a global map at runtime. Pure learned raw outputs are evaluated separately; they are not reliable. The odometry integrates simulated body velocity and gyro from a known starting pose. Ideal simulated range/velocity sensing is not real-world localization or SLAM; the simulator's exact position is used only by the experiment evaluator to score goal achievement.

The controller is simulation only. It is not a safety system; no actual robot transport is present.

## Training

- Original procedural analytical raycast and oracle shortest-path labels, not camera frames or physical rollouts.
- 80 disjoint training layout seeds (100–179), 12 validation layout seeds (500–511).
- 1,440 training sequences × 32 frames = **46,080 feature-label steps**; 216 validation sequences = 6,912 steps.
- 600 AdamW updates; seed 42, 48 sequences/batch, learning rate .001, 24 directional classes. Train with `python -m training_public.nav_v01 train --output training_runs/nav_v01`.
- Held-out analytical heading cross entropy 3.1416 → 0.6150; mean angular error 12.83°, within 30° 90.21%. These are offline teacher-label metrics.

## Native MuJoCo closed-loop evaluation

Six layouts (three familiar procedural examples and three never-used layout seeds 1001–1003) × three robot initial seeds (101,202,303) × four methods = 72 trials. All use the same corrected base-frame proprioception mapping, frozen PPO actor, sensor ray geometry, odometry, goal tolerance .35 m, 32 s timeout, obstacle contact, fall, and boundary checks.

| Method | All six layouts | Unseen three layouts | Mean completion time (all successes) |
|---|---:|---:|---:|
| Direct goal control | 3/18 | 0/9 | 11.11 s (only open scenes) |
| raw GRU | 0/18 | 0/9 | — |
| Ray heuristic with side hysteresis | 18/18 | 9/9 | 15.15 s |
| **GRU-guided hybrid** | **18/18** | **9/9** | **14.63 s** |

On the three unseen layouts the hybrid mean travel is 4.57 m and mean completion time 14.95 s, compared with 4.75 m and 15.50 s for the same heuristic controller without learned direction scores. Sample sizes are small and layouts share a generator; no statistical or broad real-world generalization claim is made. **The pure GRU fails all 18 tests** (15 contacts, 3 timeouts). The hybrid matches the heuristic's success rate and modestly reduces length/time, not proof that learning alone solves navigation.

The geometry differs from the old public v1 oracle A* benchmark; mapping of the simulated base gyro and velocity has also been corrected (free-joint local angular velocity and body transform of world translational velocity). Do not compare earlier aggregate rates as an apples-to-apples ablation.

## Reproduce and download

```bash
python -m pip install -r requirements-training.txt
python -m benchmark.fetch_assets
python -m training_public.nav_v01 evaluate --weights models/nav_v01.npz --output training_runs/nav_v01_eval.json
```

[Checkpoint](../models/nav_v01.npz) · [Training config](../configs/learned_nav_v01.json) · [Training report](../evidence/nav_v01_training.json) · [72 full trial records](../evidence/nav_v01_closed_loop.json)

## Limitations

The learned policy is a local waypoint proposer plus explicit steering, not a learned low-level locomotion policy. Simulated ideal sensors, known initial pose, static obstacles and modest perturbations only. No victim detection, dynamic hazard, dark/occluded scenes, real localization, real robot or broad terrain claims. Need closed-loop data aggregation and recovery, more varied and held-out geometries; raw learned model is not deployable as a stand-alone navigation controller.
