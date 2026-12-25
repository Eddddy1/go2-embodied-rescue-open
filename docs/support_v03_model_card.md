# Support perception v0.3 primary: measured geometry gate under attitude and occlusion

**Research artifact; stress safety target not met.** This candidate preserves the earlier v0.2 models. It is trained from scratch on new scene groups; no prior test data were used for fitting or calibration. The exact same new sensor arrays are used to evaluate the frozen v0.2 robust/depth baselines.

## Sensor and label contracts

The v0.3 virtual rig is a native MuJoCo mocap body with sampled roll/pitch and physically body-attached box occluder in qualifying layouts. Rays include both world geometry and self geometry; self-hit is masked using the known sensor-rig geometry ID and marked invalid. The slanted depth fan is gravity-aligned and steerable in simulation, with actual body-attitude-transformed mount origin and self-occlusion. It does **not** reproduce a real mechanically fixed depth camera, Go2 self-mesh, IMU gravity errors, material response or dynamics. The scene is the same static planar-platform/hole/block family as v0.2.

Nominal: range noise 4 mm, independent dropout 3%, base-height jitter ±2.5 cm, roll/pitch ±5° and occluder probability 35%. Stress: 12 mm, 15%, ±5.5 cm, ±12° and 85%. An actual ray at the rig base estimates ground reference. The classifier uses only measured height/validity, reference validity, horizontal rays and robust summary features; world pose, geometry labels, scene IDs, attitude and occluder flags are **not** provided as model features. Attitude is used solely to place the simulated sensor. The label oracle is the v0.2 independent corridor/geometry grid, with pose stratification; static supported labels are not locomotion or stable-footstep guarantees.

## Independent group counts

| Split | Seeds | Frames | Unsafe | Supported | Unknown |
|---|---|---:|---:|---:|---:|
| Train nominal | 1310–1321 | 1,800 | 1,387 | 1,737 | 2,276 |
| Train stress | 1410–1421 | 1,800 | 1,346 | 1,675 | 2,379 |
| Calibration nominal | 1510–1515 | 900 | 693 | 853 | 1,154 |
| Calibration stress | 1610–1615 | 900 | 705 | 886 | 1,109 |
| Fresh nominal | 1710–1717 | 1,200 | 930 | 1,121 | 1,549 |
| Fresh stress | 1810–1817 | 1,200 | 842 | 1,215 | 1,543 |

Total 52 layouts, 7,800 static frames, 23,400 correlated labels. Fresh nominal/stress datasets were generated after the primary model, gate and threshold were frozen. Actual self-hit counts were 10,284 nominal and 65,078 stress fresh test rays (out of 670,800 total rays each), recorded per scene.

## Training and calibration

Shared 151-input robust MLP, widths 64/32, dropout .14, AdamW weight decay .004, class weights 2.4/1/1.5. We search checkpoints every 5 epochs, a predefined grid of measured coverage/positive-height hit count/negative-height hit count/reference validity gates and confidence thresholds. Only calibration data enter selection; maximize the worse supported recall in nominal and stress regimes subject to each scene unsafe and unknown false-supported rates <=2.5% empirically, plus the **pooled naive 95% Wilson upper** <=2.5% per class/regime. This is intentionally strict empirical calibration, not a statistical or physical safety guarantee.

Selected epoch **35**, confidence threshold **.89**, require valid reference, coverage >=77%, fewer than 5 positive-height returns (>0.055 m) and fewer than 4 negative-height returns (<-0.075 m). Calibration nominal recall 622/853 (72.92%), unsafe 9/693 (1.30%), unknown 16/1,154 (1.39%). Stress recall 281/886 (31.72%), unsafe 8/705 (1.13%), unknown 10/1,109 (0.90%).

## Fresh test results

| Nominal metric | v0.2 robust, same input | v0.3 confidence only | v0.3 measured gate |
|---|---:|---:|---:|
| Supported recall | 900/1121 (80.29%) | 897/1121 (80.02%) | 872/1121 (77.79%) |
| Unsafe false support | 14/930 (1.51%) | 17/930 (1.83%) | 15/930 (1.61%) |
| Unknown false support | 11/1549 (0.71%) | 14/1549 (0.90%) | 12/1549 (0.77%) |

| Stress metric | v0.2 robust, same input | v0.3 confidence only | v0.3 measured gate |
|---|---:|---:|---:|
| Supported recall | 525/1215 (43.21%) | 626/1215 (51.52%) | 454/1215 (37.37%) |
| Unsafe false support | 27/842 (3.21%) | 52/842 (6.18%) | 27/842 (3.21%) |
| Unknown false support | 17/1543 (1.10%) | 43/1543 (2.79%) | 22/1543 (1.43%) |

The measured gate reduced same-model stress unsafe false-support by 25 cases, but reduced supported recall by 172, and did **not** reduce aggregate unsafe error below the same-input v0.2 robust baseline. Worst-scene unsafe false-support reached 4.10% nominal and 7.08% stress, despite per-scene calibration constraints. Stress false-support aggregate 3.21% violates the requested ≤2.5% target. Naive Wilson intervals and 4,000-replicate scene-cluster bootstrap intervals are included for each aggregate; nominal gate unsafe scene-bootstrap interval [0.60%, 2.69%], stress [1.70%, 4.81%]. Stress supported recall cluster interval [33.36%, 40.71%]. Few scene groups and correlated samples preclude interpreting these intervals as safety bounds.

A secondary diagnostic gate was independently selected using only the frozen checkpoint and original calibration sets (after training, before reading fresh test outcomes), using pooled empirical <=2.5% constraints without Wilson/per-scene restrictions. Coverage .65, threshold .755 with same height/reference checks: fresh nominal recall 957/1121 (85.37%), unsafe 20/930 (2.15%), unknown 24/1549 (1.55%); stress recall 608/1215 (50.04%), unsafe 43/842 (5.11%), unknown 38/1543 (2.46%). It fails the stress target more severely and is **not** selected as a replacement.

## Reproduction

Install the public training requirements, then:

```bash
python -m training_public.support_v03 generate_fit --data training_runs/support_v03_data --output training_runs/support_v03_run
python -m training_public.support_v03 train --data training_runs/support_v03_data --output training_runs/support_v03_run
python -m training_public.support_v03_secondary select --data training_runs/support_v03_data --output training_runs/support_v03_run
python -m training_public.support_v03 generate_test --data training_runs/support_v03_data --output training_runs/support_v03_run
python -m training_public.support_v03 test --data training_runs/support_v03_data --output training_runs/support_v03_run
python -m training_public.support_v03_secondary test --data training_runs/support_v03_data --output training_runs/support_v03_run
python -m unittest discover -s tests -p test_support_v03.py
```

Strict numeric-only NPZ weights in `models/support_v03_weights.npz`; use `training_public.support_v03_inference.load_weights` and `classify` with selected gate/threshold recorded in `evidence/support_v03_results.json`. The JSON contains config, full training loss/calibration curves, data receipts/checksums, confusion matrices, confidence intervals and per-scene results. Four tests passed for split disjointness, actual native self-occlusion and pitch/roll ray origin, geometric veto/CI, and checkpoint loading. Source and project-trained model under Apache-2.0; no private data or robot assets distributed. No ROS integration, dynamic traversal, real robot or deployment safety has been validated.
