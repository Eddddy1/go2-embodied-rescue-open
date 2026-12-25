# Go2 terrain-conditioned residuals (experimental)

**Scope:** MuJoCo locomotion on a narrow, transverse strip course. No robot deployment, no sensor-only map claim, no certification. Both experimental actors are newly trained on synthetic simulation data under Apache-2.0. Neither is a standalone locomotion policy: the third-party public frozen actor and Go2 MJCF are downloaded from the repository's hash-pinned asset lock and remain BSD-3-Clause licensed. See `assets/asset_lock.json` and `NOTICE`. No private checkpoints or competition test assets are used.

## Protocol

At 50 Hz the frozen 45-dimensional policy observes body gyro, projected gravity, commanded planar velocity/yaw rate, joint positions/velocities and last raw actions. Added inputs are six oracle geometry height samples (at x offsets -0.25, 0, .15, .30, .45, .60 m, scaled by .13 m), longitudinal body velocity, cross-track position and base height. Residuals are bounded to ±0.15 rad at the joint target and ±0.25 m/s commanded longitudinal velocity around the 0.7 m/s feedback baseline; joint torque limits stay identical. Heading/cross-track corrections are shared between all compared methods. Terrain variations use independently seeded start pose, strip centers ±0.075 m and strip heights multipliers [0.85, 1.12]. Geometry measurements are exact simulator geometry, not measured from camera/LiDAR.

Success requires x≥3.25 m, |y|<0.35 m, no same-step fall, in 20 s. Four full-width strips must therefore be traversed inside the |y|≤0.8 m corridor; detouring around them is not allowed. Fall: z<.19 m or upright rotation element<.55 after 15 startup steps. No forward maximum progress increase of .015 m for 200 steps causes STALL. Cross-track departure causes OUT_OF_CORRIDOR. The stall watchdog terminates a simulation, not a physical self-recovery controller; stand-up/recovery is still unverified. Max progress is an approximate running watermark, updated on increments of .015 m. These are dedicated locomotion trials, not the original benchmark's navigation success definition.

## Reproduce

From the repo root, after installing `requirements-residual.txt` into a Python virtual environment:

```sh
python -m benchmark.fetch_assets
python -m training_public.terrain_residual --output training_runs/terrain_v01 --steps-per-stage 8192
python -m training_public.terrain_search --output training_runs/terrain_search_v01
python -m training_public.terrain_residual --checkpoint models/terrain_residual_ppo_v01.npz --output training_runs/ppo_replay
python -m training_public.terrain_search --checkpoint models/terrain_search_v01.npz --output training_runs/search_replay
python -m unittest discover -s tests -p test_terrain_residual.py -v
```

Checkpoints are NumPy NPZ arrays loaded with `allow_pickle=False` and validated for shapes and finiteness; they do not embed or redistribute the third-party policy. PPO exports only 3 deterministic actor affine layers with Tanh hidden activations (54→64→64→13), verified against SB3 predictions. The search actor is a 13-element parameter vector of front/rear symmetric thigh/calf and longitudinal speed corrections, learned by simulator score-based cross-entropy search. Inference uses the same respective simulator-only controllers.

## PPO experiment (failure analysis)

Seed 17; 8,192 environment steps per terrain-height stage (.5, .75, 1.0), total 24,576. A 2-layer MLP uses PPO (learning rate 3e-4, 512 rollouts, batch 128, five epochs, gamma .995, GAE .95, clip .2), initially zero-mean residuals and exploration log std −1.2. Training layouts are randomized. The six fixed evaluation seeds include 101/202/303, previously used to choose baseline speed, so they are not a fully untouched benchmark. The three remaining seeds were not used to choose speed.

| Terrain | Frozen baseline success | PPO success | Baseline falls | PPO falls | Baseline mean max X | PPO mean max X |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 0/6 | 0/6 | 5/6 | 6/6 | 1.833 m | 2.175 m |
| Perturbed | 2/6 | 0/6 | 4/6 | 5/6 | 2.307 m | 1.481 m |

The PPO residual improved nominal maximum forward progress, but did not improve completion, became less stable on perturbed layouts and is **not a recommended deployment model**. The perturbed case also had one corridor departure. Evidence is retained as a negative experimental result; repeated trials should not be conflated with independent scenes or real hardware tests.

## Structured policy search

The second experiment constrains corrections to bilateral symmetric fore/hind leg thigh/calf adjustments and controlled speed adaptation as a function of oracle height, rise and drop. It does not train a new low-level actor from scratch. Training seeds 51–53 are distinct from evaluation seeds 701, 802, 903, 1004, 1105, 1206. This second evaluation was selected before starting the search, and all six seeds were unused by the PPO/speed development probe.

Search uses 5 generations × 10 candidates × 3 train rollouts = 150 episodes, each generation retains elite parameter candidates based on maximum longitudinal progress + 3 × success − 0.4 × fall − 0.2 × cross-track deviation. Initial training terrains have scale .85; remaining 4 generations use full-height randomized strips. The zero-residual baseline is retained as a search candidate. The per-generation elite scores and individual trial results are saved to evidence JSON.

| Dedicated terrain criterion | Frozen success | Structured residual success | Frozen falls | Structured falls | Frozen mean max X | Structured mean max X |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 0/6 | 2/6 | 6/6 | 2/6 | 1.749 m | 2.659 m |
| Perturbed | 2/6 | 1/6 | 3/6 | 2/6 | 2.379 m | 2.242 m |

Across both course types, 3/12 vs 2/12 successes and 4/12 vs 9/12 falls. Four lateral corridor departures occurred with the residual vs zero for the baseline. One nominal-course success overshot x=5 m (5.057 m), beyond the original navigation benchmark's outer bounds; the dedicated completion criterion records it as a traversal, but it would fail that benchmark. Under a stricter x<5 bound the nominal improvement would be 0→1/6. Absolute completion remains low, no positive generalization claim is justified, and the model is for research only. Precise stop control, cross-track recovery, independent terrain sensing, and broader terrain evaluation remain open.

Evidence: `evidence/terrain_residual_ppo_v01.json`, `evidence/terrain_search_v01.json`. All results were measured in MuJoCo 3.3.7, ONNX Runtime 1.23.2 and CPU PyTorch 2.7.1; reproducibility commands above use locked dependencies.
