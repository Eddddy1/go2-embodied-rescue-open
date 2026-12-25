# v0.2 robust support candidate — new frozen holdouts, not a deployment release

## Independent experiment

Following the v0.2 near-ground depth experiment, one regularized candidate was trained on the prior **nominal training and calibration partitions only**, plus fresh, native MuJoCo high-noise scene data. Original v0.2 nominal and stress test files were never used for fitting or selection. Every new seed is disjoint from previous splits and all other new splits. Fresh test data were generated only after model/threshold selection.

| Split | Layouts | Frames |
|---|---:|---:|
| Original train seeds 510–521 | 12 | 2,160 |
| Noise-augmented train 1110–1117 | 8 | 1,440 |
| Original nominal calibration 610–613 | 4 | 720 |
| Noisy calibration 1210–1213 | 4 | 720 |
| Fresh nominal test 910–915 | 6 | 1,080 |
| Fresh stress test 1010–1015 | 6 | 1,080 |

New noisy layouts use 12 mm range noise, 15% per-ray dropout and ±5.5 cm sensor-height jitter; nominal uses 4 mm, 3% and ±2.5 cm. Native ray intersections and measured downward reference remain the only sensor information. This candidate removes the raw 324 height/mask inputs from v0.2 and uses sensor-derived summaries including row high/low height fractions and clipped row means. It has 151 input features, hidden widths 64/32, 12% dropout, AdamW weight decay .004, and weighted cross entropy (unsafe/support/unknown: 2.4/1/1.5). It does not inspect scene labels, map, pose, ID or sampling mode as input. Labels, virtual sensor geometry and static limitations are unchanged from the prior v0.2 Model Card.

The fixed training plan runs 65 epochs. Every five epochs, the candidate threshold is searched on the nominal and noisy calibration sets only, constrained to unsafe and unknown false-supported rates <=2.5% separately in both. Model/threshold selection maximizes the worse supported recall across those two calibration sets (ties broken by average recall and lower threshold). Selected epoch **30**, threshold **0.9300**, not the final epoch. Train CE 0.4954 -> 0.0685 at selected epoch; final 65-epoch CE 0.0317 but calibration minimum recall fell, supporting early stopping. Nominal calibration recall 596/667 (89.36%), unsafe false-support 11/524 (2.10%), unknown 15/969 (1.55%); noisy calibration recall 419/657 (63.77%), unsafe 13/564 (2.30%), unknown 10/939 (1.06%).

## Exact same-fresh-split comparison

The previously released v0.2 depth model (frozen threshold .9999) was evaluated without fitting on **the exact same new layouts and snapshots** as this robust candidate. Both test reports include full confusion matrices, per-scene breakdowns and counts.

| Fresh nominal metric | Earlier v0.2 depth, frozen | Robust candidate, frozen |
|---|---:|---:|
| Supported recall | 623/966 (64.49%) | 858/966 (88.82%) |
| Unsafe false-support | 10/827 (1.21%) | 15/827 (1.81%) |
| Unknown false-support | 15/1,447 (1.04%) | 15/1,447 (1.04%) |
| Supported precision | 623/648 (96.14%) | 858/888 (96.62%) |
| Accuracy | 86.76% | 95.03% |

| Fresh stress metric | Earlier v0.2 depth, frozen | Robust candidate, frozen |
|---|---:|---:|
| Supported recall | 422/998 (42.28%) | 685/998 (68.64%) |
| Unsafe false-support | 23/812 (2.83%) | 25/812 (3.08%) |
| Unknown false-support | 10/1,430 (0.70%) | 16/1,430 (1.12%) |
| Supported precision | 422/455 (92.75%) | 685/726 (94.35%) |
| Accuracy | 77.90% | 87.65% |

This is a clear recall improvement at the cost of slightly higher hierarchical hazard error, **not a uniformly safer replacement**. The nominal aggregate constraints hold, but individual nominal scenes reach 3.03% unsafe false-support. Under independent stress, both models exceed 2.5%; the robust candidate reaches 6.57% in scene 1015, and the aggregate **3.08% remains a failed safety target**. Scores are static-snapshot estimates, not independent traversal results or formal safety bounds. No real depth sensor, pitch/roll, body occlusion, dynamic footing or real-robot testing was performed. The candidate remains a research artifact and cannot be the sole support or motion safety gate.

## Reproduction and inference

Generate v0.2 original data with its published generator; this follow-up consumes only original train.npz and calibration.npz. Then generate new augmentation/calibration, fit, and finally generate/evaluate the independent tests.

```bash
python -m training_public.support_v02_robust generate_fit --base training_runs/support_v02_data --extra training_runs/support_v02_robust_data --output training_runs/support_v02_robust_run
python -m training_public.support_v02_robust fit --base training_runs/support_v02_data --extra training_runs/support_v02_robust_data --output training_runs/support_v02_robust_run
python -m training_public.support_v02_robust generate_test --base training_runs/support_v02_data --extra training_runs/support_v02_robust_data --output training_runs/support_v02_robust_run
python -m training_public.support_v02_robust test --base training_runs/support_v02_data --extra training_runs/support_v02_robust_data --output training_runs/support_v02_robust_run
python -m training_public.support_v02_robust_compare --extra training_runs/support_v02_robust_data --output training_runs/support_v02_robust_comparison.json
python -m unittest discover -s tests -p test_support_v02_robust.py
```

The script constants and `training_public/support_v02_robust.json` record numeric configuration, seed groups, and selected threshold (receipt), with the base v0.2 sensor config. Checkpoint `models/support_v02_robust_weights.npz` is numeric-only strict-loaded NPZ, including normalization statistics; use `training_public.support_v02_robust_inference.load_weights` and `classify` with the released threshold. Full training loss, per-checkpoint calibration outcomes, group receipts and hashes, final metrics and per-scene outcomes are in `evidence/support_v02_robust_results.json`; exact-same-new-splits frozen baseline comparison is `evidence/support_v02_robust_compare.json`. Source and project-trained weights Apache-2.0 under repository license. Raw generated data can be regenerated; no private data distributed.
