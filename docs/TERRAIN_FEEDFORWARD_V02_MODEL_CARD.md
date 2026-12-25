# Smoothed anticipatory feedforward terrain residual v0.2

Third, independent experiment on the ray-based corrected-frame native physics course. Compact six numeric parameters and project code are Apache-2.0; the licensed public frozen actor and robot model remain under their original BSD-3-Clause terms. No real robot, standalone policy or certified safety controller. This experiment does not reinterpret or retune any earlier holdout results.

## Method

The same measured six downward range samples and simulator pose are used. The residual is keyed to observed upcoming height and rise, not lack of progress. It can reduce the longitudinal command by at most .15 m/s; four bilateral front/rear thigh/calf coefficients apply a maximum magnitude .06 rad per target, proportional to measured ahead/near terrain. Optional tilt damping never adds forward velocity. A first-order filter (0.8 prior, 0.2 new target per 20 ms update) smooths nonzero changes. Missing/nonfinite rays, flat terrain, severe tilt or startup trigger exact-zero residual immediately rather than lingering on an unsafe command. The frozen gait actor and existing yaw/cross-track control remain active.

A predefined grid of ten candidate vectors, including exact-zero baseline, is scored on 16 training trials per candidate: eight fixed and eight perturbations. Selection uses the same success/capped-progress/fall/corridor/intervention objective as the other v0.2 experiments. All 160 native training trial observations are retained. Fresh test seeds 2911–2918 and 2921–2928 are disjoint from the earlier v0.2 and v0.1 holdouts and were declared before this training run. Strict course definition, physical ground/strip noise, fall and stall termination, and friction perturbation match the other ray-based experiments. No test-dependent candidate selection occurs.

## Reproduction

```sh
python -m pip install -r requirements-residual.txt
python -m benchmark.fetch_assets
python -m training_public.terrain_feedforward_v02 --output training_runs/terrain_feedforward_v02
python -m training_public.terrain_feedforward_v02 --checkpoint models/terrain_feedforward_v02.npz --output training_runs/terrain_feedforward_v02_replay
python -m unittest discover -s tests -p test_terrain_feedforward_v02.py -v
```

Checkpoint is a six-parameter NPZ, finite numeric coefficients checked for allowed range, no pickle execution.

## Results

| Terrain | Frozen success | Feedforward success | Frozen falls | Feedforward falls | Frozen stalls | Feedforward stalls | Mean max X (baseline→feedforward) |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed_rubble | 1/8 | 5/8 | 1 | 1 | 6 | 2 | 1.766→2.670 m |
| perturbed_rubble | 6/8 | 5/8 | 2 | 3 | 0 | 0 | 2.938→2.812 m |

Train-only selected candidate 1: [0.3, 0, 0, 0, 0, 0], objective 5.334 vs baseline 2.169. This is a pure speed-reduction model, not a trained leg-lift controller: maximum reduction .075 m/s; coefficients for all joint targets and tilt damping are zero. Training successes 3→9/16 and falls 3→2.

Fresh held-out fixed-course completion rises 1→5/8, stalls 6→2, and falls stay at 1. Perturbed completion declines 6→5/8, falls 2→3. Across the mixed holdout, completion increases 7→10/16 (+18.75 percentage points), and stalls decrease 6→2; however falls increase 3→4, failing a no-regression safety gate. No out-of-corridor or timeout failures occur. This is useful evidence of nominal and aggregate completion benefit, not robust all-terrain advancement. The studied candidate is experimental; do **not** promote it over the corrected frozen default. More diverse independent layouts and safe gait-contact supervision are necessary; the extra perturbation fall has not been causally diagnosed. No post-test candidate selection or tuning performed.

Raw trials `evidence/terrain_feedforward_v02.json`; training calibration curve `evidence/terrain_feedforward_v02_learning_curve.csv`. Checkpoint SHA-256: `74ae477b6c8248f820414b8ccdfc3486aab1f6407c5614b5cd89f4744161611c`.
