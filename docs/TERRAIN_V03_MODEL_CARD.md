# Risk-constrained anticipatory terrain residual v0.3

Simulator-only calibration of a bounded six-numeric-parameter residual around the same pinned third-party frozen locomotion actor and MuJoCo Menagerie Go2. Project code and self-generated parameters are Apache-2.0; third-party assets and policy remain BSD-3-Clause under the asset lock. No private data, hardware validation, independent stand-up/recovery, real sensor accuracy or certified safety claim.

## Method and protocol

The v0.2 feedforward policy improved mixed completion but added one fall. This experiment changes the selection method: use a predeclared train grid, shortlist only candidates with no aggregate fall/corridor regression and at least baseline completion on train, then use fresh separate validation to enforce the same constraints per terrain family (fall and corridor departures) plus aggregate completion. Among feasible validation candidates, choose maximum completion, then fewer falls and corridor exits, then the fixed objective from v0.2. The exact-zero residual is always included and can win. Test is never used to select parameters.

The actor consumes physical downward MuJoCo range rays, inferred height profile and corrected-frame angular rate / projected gravity, plus simulator pose. It does not query the terrain layout array for sensing. Range origin and direction use simulator body pose, so this is not a sensor-only robot-control system. Ahead height and rising edge are mixed to adjust longitudinal speed (maximum reduction .1 m/s; no sudden acceleration or reverse command). Optional early tilt and pitch-rate damping contribute to speed reduction; optional small symmetric thigh/calf offsets are at most .0375 rad, with rear offsets half magnitude. Nonzero residual action inherits a first-order .8/.2 low-pass filter. Missing/nonfinite rays, flat terrain, incomplete startup or severe tilt restore zero residual immediately; the frozen gait actor is still active, not a physical emergency stop. This is proactive motion conditioning rather than post-fall stand-up.

Three generated terrain families:
- Fixed: the original nominal four raised strips and 0.9 ground friction.
- Perturbed: original strips with random center and height; sliding friction [0.75,1.15].
- Irregular: the perturbed base is further physically modified in MuJoCo (strip half-width x 0.13–0.26 m, y center ±0.12 m, half-width y 0.9–1.1 m, additional height multiplier 1.05–1.35, yaw ±0.22 rad). These are irregular skewed transverse strips, not arbitrary rock piles; corridor limits and endpoint check do not prove each foot contacts every strip.

All terrain variants are generated from the public scene. Strict endpoint success is x≥3.25 m, x<5.0 m, |y|<.35 m without fall. Watchdog: corridor departure |y|>.8 m, x<−.5 m or x≥5, existing fall/200-step stall detection and 20 s deadline. Baseline, the exact v0.2 selected speed-only formula (reference), and v0.3 candidate are evaluated on identical fresh test seeds and generated physics.

Predeclared configuration is `training_public/terrain_v03.json`: 11 candidates × 15 train trials (5 per family), independent validation 15 per shortlisted candidate (up to three eligible nonzero candidates plus baseline), and independent 8×3 family test cases. Test arms are repeated under matching seeds (24 paired tests, three policies). Train, validation and test are fully disjoint; previous v0.1/v0.2 development and test seeds are also distinct.

## Reproduction

```sh
python -m pip install -r requirements-residual.txt
python -m benchmark.fetch_assets
python -m training_public.terrain_v03 --output training_runs/terrain_v03
python -m training_public.terrain_v03 --checkpoint models/terrain_v03.npz --output training_runs/terrain_v03_replay
python -m unittest discover -s tests -p test_terrain_v03.py -v
```

Checkpoint contains six bounded finite numeric parameters; exact-shape and range validation, `np.load(...,allow_pickle=False)`. Raw training, validation, all paired test receipts and calibration curve kept without selecting on test.

## Measured selection outcome

Training: 165 native trials; highest scoring training candidate #10 achieved 8/15 completions, 3 falls, zero corridor departures versus baseline 4/15, 5 falls and one corridor departure. Shortlisted nonzero candidates #10, #1 and #3 were re-evaluated on 15 distinct validation trials each, plus zero.

| Validation candidate | Success | Falls | Stalls |
|---|---:|---:|---:|
| 0 | 6/15 | 3 | 6 |
| 10 | 7/15 | 7 | 1 |
| 1 | 7/15 | 6 | 2 |
| 3 | 6/15 | 4 | 5 |

All nonzero candidates failed the fall non-regression constraint during validation; the selected checkpoint is exact zero residual, not a useful new locomotion policy. The risk gate prevents promotion despite training improvements. No test-based selection performed.

## Fresh held-out results

| Terrain | Frozen success/falls | v0.2 reference success/falls | Selected v0.3 success/falls |
|---|---:|---:|---:|
| fixed | 2/8, 1 | 6/8, 2 | 2/8, 1 |
| perturbed | 3/8, 4 | 3/8, 1 | 3/8, 4 |
| irregular | 0/8, 5 | 0/8, 5 | 0/8, 5 |

Across 24 fresh cases, the frozen and selected v0.3 policy both achieved 5/24 success with 10/24 falls. The v0.2 reference achieved 9/24 success with 8/24 falls, but nominal falls increased 1→2 (violating the per-domain gate), and its independent validation falls increased 3→6. It therefore remains research-only despite better aggregate test outcomes. Irregular skewed/high strips had zero completions for all arms. Baseline remains the default; more independent training episodes, terrain curriculum and verified contact-aware locomotion are needed for robust gains.

Evidence: `evidence/terrain_v03.json`, `evidence/terrain_v03_calibration_curve.csv`. All numerical trials are included. Selected checkpoint SHA-256: `75b0959f9ae08830e81a9010ba232945d4b6decebe74c25bde35dc6cc611a1ae`.
