# Very-small low-speed/range gate v0.3 (separate calibration)

This independent simulator-only experiment uses the same three public generated terrain families and validation safety gate as `TERRAIN_V03_MODEL_CARD.md`. Its four-parameter original coefficient vector and code are Apache-2.0; pinned public robot and policy remain BSD-3-Clause. No real robot performance, sensor accuracy, physical emergency stop, or self-righting capability is claimed.

The frozen corrected-frame locomotion actor is normally unchanged. A continuous tiny longitudinal adjustment of magnitude at most 0.025–0.05 m/s is enabled only when physical ray measurements indicate upcoming terrain and measured body forward velocity is below a learned threshold. The gate decays with measured elevation, higher speed and decreased upright posture. Posture warning removes the correction instead of suddenly braking the robot. A 0.9/0.1 temporal filter smooths the correction; invalid/no terrain or severe tilt removes it immediately. There are no joint residuals, turn oscillations, pause/restart pulses, stall-driven boosts or negative absolute velocity commands. The base gait policy remains active.

Candidate grid: eight predefined bounded signed speed coefficients and thresholds, four train seeds per family (96 native trials). Independent validation uses the same strict per-family fall/corridor and aggregate completion gate as the primary v0.3 calibration, with a zero residual included and up to three train-eligible nonzero candidates. Test consists of 18 fresh paired cases, six per family. No seeds from the preceding experiment (or v0.2) are reused. The config `training_public/terrain_smallguard_v03.json` fixes the candidate grid and all splits before training.

## Reproducibility

```sh
python -m pip install -r requirements-residual.txt
python -m benchmark.fetch_assets
python -m training_public.terrain_smallguard_v03 --output training_runs/terrain_smallguard_v03
python -m training_public.terrain_smallguard_v03 --checkpoint models/terrain_smallguard_v03.npz --output training_runs/terrain_smallguard_v03_replay
python -m unittest discover -s tests -p test_terrain_smallguard_v03.py -v
```

The NPZ contains four finite bounded numeric coefficients, validated before inference and loaded with `allow_pickle=False`. Training, validation and test are stored independently in the evidence receipt.

## Measured outcomes

96 native training trials; candidate #6 achieved 5/12 successes and 2 falls versus baseline 3/12 successes and 5 falls. A separate 48-trial validation phase compared three shortlisted candidates plus baseline.

| Validation candidate | Success | Falls | Stalls | Corridor exits |
|---|---:|---:|---:|---:|
| 0 | 2/12 | 6 | 3 | 1 |
| 6 | 3/12 | 5 | 4 | 0 |
| 1 | 3/12 | 6 | 3 | 0 |
| 3 | 2/12 | 5 | 4 | 1 |

Risk-constrained validation selected candidate #6: −0.05 m/s maximum reduction, forward body speed below 0.3 m/s, measured rise only, upright warning threshold 0.85. Validation improved completion 2→3/12, falls 6→5, corridor exit 1→0, with no per-family fall or exit increases. Test remained untouched until that choice was fixed.

| Fresh terrain | Frozen success/falls | Selected success/falls |
|---|---:|---:|
| fixed | 0/6, 3 | 0/6, 2 |
| perturbed | 4/6, 2 | 3/6, 2 |
| irregular | 1/6, 2 | 0/6, 3 |

Overall test success falls 5→3/18 with the same aggregate 7 falls; one additional irregular-family fall. The candidate passed independent validation but did not generalize in fresh test. No default promotion; the corrected frozen baseline remains preferred. The measured effect of the tiny slowdown was not robust on harder or perturbed terrain. No further tuning on test seeds; retain this negative result and candidate checkpoint for reproduction only. More diverse independently generated training/validation terrain and contact-aware locomotion are unresolved requirements.

Evidence: `evidence/terrain_smallguard_v03.json`, `evidence/terrain_smallguard_v03_calibration_curve.csv`. Checkpoint SHA-256: `faa110cc89f8540874a5d0a5690a58358691fe12a9d656af1fc1914af921ebad`.
