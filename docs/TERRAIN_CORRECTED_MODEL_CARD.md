# Corrected-frame terrain residual (separate experiment)

This experimental locomotion controller is not a separately trained full robot policy. It uses the same publicly licensed frozen actor, physics and articulated-Go2 assets from the hash-pinned asset lock. It trains only a compact 12-parameter bounded residual in synthetic simulation. Apache-2.0 project code and original NPZ parameters; third-party assets and actor remain BSD-3-Clause under their original terms. No private assets, no real hardware testing, no sensor-only observations.

## Why the second experiment?

The preceding terrain residual experiments use the repository's original `mj_objectVelocity(..., mjOBJ_BODY, ..., 1)` convention. The MuJoCo Menagerie body's inertial-frame axes differ from the body kinematic axes expected by the pretrained walk policy. Direct access to free-joint angular velocity and rotation of world translational velocity into the base frame makes this convention explicit: `vel = [qvel[3:6], R.T @ qvel[:3]]`. Both baseline and learned controller use that corrected convention; the legacy-frame checkpoints are not mixed.

The dedicated strict course uses the same four strips and 20-second horizon. Success requires 3.25≤x<5.0 m and |y|<.35 m, no fall; out of corridor is |y|>.8 m, x<−.5 m, or x≥5 m. Fall and 200-update stall are detected as in the first experiment. Terrain perturbation uses random strip centers and heights within the ranges in the original card.

The residual consumes base proprioception and six oracle height profile samples, longitudinal speed and cross-track measurements, plus stall fraction. The 12-parameter structured policy adjusts symmetric fore/hind thigh and calf targets (±.15 rad, ramped), longitudinal velocity (±.25 m/s), lateral velocity (±.15 m/s) and yaw rate (±.3 rad/s). A learned bounded speed adjustment responding to stall is evaluated as a motion recovery mechanism; actual fall recovery and safe stand-up are not implemented. The baseline is the same environment with zero residual. The search objective caps progress at x=3.25 to avoid rewarding overshoot, rewards strict success and penalizes falls and corridor failures.

## Reproduce

```sh
python -m benchmark.fetch_assets
python -m training_public.terrain_corrected --output training_runs/terrain_corrected_v01
python -m training_public.terrain_corrected --checkpoint models/terrain_corrected_v01.npz --output training_runs/terrain_corrected_replay
python -m unittest discover -s tests -p test_terrain_corrected.py -v
```

Search: seed 81; six generations, ten candidate vectors each. Each candidate is scored on three fixed training seeds (61, 62, 63) and one perturbed training seed (64), 240 total training trials. Zero and incumbent candidates are included each generation, while remaining candidates sample a diagonal elite distribution. Selection uses training seeds only. Test seeds (1407, 1508, 1609, 1710, 1811, 1912) were not used in either prior model development or the second search. Evaluation repeats these seeds independently for fixed and perturbed layouts (12 paired comparisons). No test selection of weights.

Model consists of 12 float32 parameters in NPZ; load with `allow_pickle=False`, strict shape and range checks. This checkpoint is not a robot deployment artifact.

## Measured results

| Course | Frozen success | Residual success | Frozen falls | Residual falls | Frozen stalls | Residual stalls | Mean max X (baseline → residual) |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed_rubble | 2/6 | 4/6 | 2 | 2 | 2 | 0 | 2.432 → 2.765 m |
| perturbed_rubble | 6/6 | 4/6 | 0 | 2 | 0 | 0 | 3.254 → 2.819 m |

Fixed-course completion doubled from 2/6 to 4/6, stalls reduced from 2 to 0, while falls remained 2. Perturbed-course completion fell from 6/6 to 4/6 and two additional falls occurred. Across both courses success remained 8/12 (no overall improvement), while falls increased 2→4. No corridor departures or timeouts were observed. Four train-seed elite trials succeeded, but that result is not generalization evidence. The optimization has a nominal-course benefit and an out-of-distribution cost; do not claim reliable all-terrain capability. The corrected frozen baseline is preferred across this small mixed evaluation.

Checkpoint SHA-256: `dc6766cc0ddff7c4b91f5e9c8602db115f0510b12e421f3a5b13a4e9b313e78a`. Raw receipt: `evidence/terrain_corrected_v01.json`.
