# Go2 v0.3 — generalization and risk-constrained validation

All data/checkpoints are newly generated public procedural simulations. No original private contest recordings, checkpoints or historical test records distributed.

## Direct learning: broader navigation layouts and robust testing

v0.3 retains direct high-level GRU inference, no teacher or path-planner at runtime. Native geometry adds rotated and sequential obstacles, displaced target and broader initial position/yaw. The frozen low-level public PPO and ideal simulated odometry remain. Models start from v0.2 BC, rehearse only published training data, and train on 64 native teacher episodes (9,610 timesteps), 32 mixed collection episodes (4,919 timesteps) and 400 analytical rollouts (40,027 steps).

| Independent paired trial protocol | Rule teacher | v0.2 BC | v0.2 correction | v0.3 BC | v0.3 correction |
|---|---:|---:|---:|---:|---:|
| New rotated/multi-barrier | 24/24 | 23/24 | 24/24 | **24/24** | **24/24** |
| 60 mm noise / 6% dropout, fresh layouts | 8/8 | 7/8 | 7/8 | **8/8** | **8/8** |
| Previous-family fresh layouts | 8/8 | 7/8 | 8/8 | **8/8** | **8/8** |
| Total (3 protocols, 200 policy trials) | 40/40 | 37/40 | 39/40 | **40/40** | **40/40** |

In the exact 24 new-layout nominal comparisons v0.3 correction reduces mean successful time 16.85→15.54 s and path 5.107→4.683 m versus prior correction, with equal success. The rule teacher remains slightly faster. New scene families still share a limited static-obstacle generator.

Fixed data-loader memory amplification (compressed arrays loaded once) and replaced fully materialized window buffers with lazy sampling. The 64/8/32 episodes' lossless native float32 arrays are published as 13 exact numeric shards. [Navigation model card](NAV_V03_MODEL_CARD.md) · [Curves](../evidence/nav_v03_training_curve.svg) · [Dataset registry](../datasets/README.md).

## Support perception: attitude, occlusion and uncertainty

Primary single-view model is trained from 7,800 native snapshots, including roll/pitch, body-attached occluder, noise and dropout. Calibration constraints use pooled Wilson and per-scene risk. On independent stress scenes, primary gate reduces unsafe false support compared with confidence-only (6.18→3.21%) but not versus v0.2 robust (3.21%); it also reduces recall (43.21%→37.37% against prior robust). Gate fails independent stress target. [Primary model card](support_v03_model_card.md).

### Dual-view follow-up (fresh matched scenes)

A separate second experiment uses two physically separated native ray fans and three measured downward reference rays; 7,800 additional static frames across 52 disjoint scene groups. The strict checkpoint/gate are selected before producing the fresh 16 test groups. Same simulated poses, intentionally different sensor observations:

| Metric | v0.2 robust (single) | v0.3 primary (single) | v0.3 dual strict |
|---|---:|---:|---:|
| Nominal supported recall | 59.34% | 56.31% | 65.74% |
| Nominal unsafe false-support | 1.24% | 1.36% | 0.68% |
| Stress supported recall | 45.57% | 37.65% | 39.86% |
| Stress unsafe false-support | 26/872 (2.98%) | 17/872 (1.95%) | **13/872 (1.49%)** |
| Stress unknown false-support | 0.84% | 1.03% | 0.51% |

Stress effective depth coverage 72.08%→90.62%, reference validity 85.33%→93.25%. **Aggregate stress point estimate meets the ≤2.5% target**. Worst scene 2.91%, naive pooled Wilson upper 2.53%, and support recall is lower than v0.2 on this stress split: do not certify per-scene or hardware safety. Scene-cluster bootstrap stress unsafe interval [0.91%,2.07%]. A secondary less conservative gate is reported as rejected (78.36% stress recall, 4.36% unsafe false support). [Dual model card](support_v03_dual_model_card.md).

## Terrain: risk-constrained candidate selection and failure analysis

Three distinct physical strip families (nominal, perturbed friction/height, irregular higher and yawed strips) are generated in MuJoCo; actual native ray intersections are used, but still simulator pose/floor reference. Across both studies 369 native train/validation trials and 42 distinct paired test conditions were used.

- Main risk-gated calibration: all nonzero shortlisted candidates increase validation falls; exact-zero residual wins. On 24 fresh conditions, baseline/selected 5/24 success, 10 falls. Earlier v0.2 reference 9/24 success, 8 falls aggregate but increases fixed-course falls; irregular 0/8 for all, no promotion.
- Smaller low-speed/height-gated residual passes independent validation (3/12 success, 5 falls vs baseline 2/12, 6 falls); on fresh 18 test conditions success 5→3/18 and falls 7→7 (domain regression), so reject.

[Risk-constrained study](TERRAIN_V03_MODEL_CARD.md) · [Tiny-gate negative study](TERRAIN_SMALLGUARD_V03_MODEL_CARD.md). Both checkpoint replays are reproducible; the selected zero checkpoint is intentionally a non-learned fallback, not a successful new locomotion model. Keep baseline as default. Genuine robust irregular terrain traversal remains open.

## Engineering / limitations

[Model registry](../models/README.md) · [Hash manifest](../SHA256SUMS.json). All metrics are simulation only. Confidence intervals use scene clusters for support data, not a certification; no physical sensor performance, dynamic obstacle, SLAM or real Go2 terrain validation claim.
