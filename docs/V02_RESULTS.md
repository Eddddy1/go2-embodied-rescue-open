# Go2 v0.2 — second-stage repair

Reproducible, newly generated simulation experiments; all artifacts are project-owned numerical weights and public procedural data. Original private competition datasets, models and results are not released.

## High-level GRU closed loop

v0.1 raw heading classification failed. v0.2 changes the learning target from 24 headings to continuous bounded body commands, with a recurrent state and auxiliary detour-side supervision. Runtime uses the network only for navigation commands, ideal simulated odometry, measured ray ranges, simple command/goal limits, and existing third-party PPO locomotion.

| 18 paired fresh native trials | Success | Contact | Timeout |
|---|---:|---:|---:|
| v0.1 raw | 0/18 | 14 | 4 |
| Same-sensor rule teacher | 18/18 | 0 | 0 |
| v0.2 BC | **17/18** | 1 | 0 |
| v0.2 DAgger-style correction | **17/18** | 1 | 0 |

The learned high-level policy has a substantial reproducible closed-loop improvement; the teacher is still more reliable. On six additional independent noisy-sensor layouts, each v0.2 checkpoint and teacher reached 6/6. BC was faster on nominal successful rollouts; correction did not raise overall success. Both are research-only. [Navigation card](NAV_V02_MODEL_CARD.md) · [Native replay](../assets/nav_v02_demo.mp4) · [Training curves](../evidence/nav_v02_training_curve.svg).

## Support perception

A static virtual downward-depth ray rig and horizontal LiDAR replace insufficient horizontal-only inputs. 3,960 frames from 22 train/calibration/test groups (11,880 correlated corridor labels). On 6 held-out groups, safe support recall 67.30%, unsafe false-support 2.31%, unknown false-support 1.05%; same-data horizontal-only recall 4.21%. Under harder noise/dropout on six additional groups, recall falls to 39.74% and unsafe false-support rises to 3.96%. A gate of .9999 is a warning of overconfidence, not safety certification. [Support model card](support_v02_model_card.md).

### Additional regularized candidate

A fresh high-noise augmentation and calibration split were added; no original test data were fitted. On the **same new nominal holdouts**, the original v0.2 frozen model and new candidate reach 64.49%→88.82% support recall, with unsafe false support 1.21%→1.81%. On the **same new stress holdouts**, recall rises 42.28%→68.64%, unsafe false support 2.83%→3.08%. New candidate calibration threshold .93 (epoch30, early selected), nominal precision 96.62%, noisy precision 94.35%. Stress unsafe error remains above the 2.5% target; do not treat candidate as a proven safety gate. [Robust model card](support_v02_robust_model_card.md).

## Terrain locomotion and recovery

The height-array oracle is replaced by actual native MuJoCo ray intersections. Terrain feedback is still sparse and simulated, with known floor datum and state from simulator; not a validated physical sensor stack. CEM trains over fixed and jitter/friction courses; on a fresh 16 paired test runs, ray residual 7/16 vs 7/16 baseline, falls 1/16 vs 1/16, stalls 8/16 vs 8/16. A distinct pause/restart candidate improves training 3/12→7/12, but on its own fresh holdout success falls 5/16→4/16 and falls increase 3→9. Both candidates remain experimental. A third **anticipatory feedforward** candidate was selected from 10 predeclared candidates ×16 training trials, bounded slow-down (≤0.075 m/s selected, no joint offset) triggered by measured forward terrain rise. On its own fresh paired 16-course holdout, fixed 1/8→5/8 and perturbed 6/8→5/8: mixed success **7/16→10/16**, stalls 6→2, falls 3→4. Mixed completion increases by 18.75 percentage points but the no-fall-regression gate fails; prefer the frozen baseline for default execution. [Range residual](TERRAIN_V02_MODEL_CARD.md) · [Pause/restart recovery](TERRAIN_RECOVERY_V02_MODEL_CARD.md) · [Anticipatory feedforward](TERRAIN_FEEDFORWARD_V02_MODEL_CARD.md).

## Data and artifact details

- New nav: 29,195 analytical kinematic samples; 32 native teacher rollouts (4,447 train timesteps), 6 native validation rollouts (839); 24 actual mixed correction rollouts (3,408). Different frames/steps/labels must not be summed as statistically independent demonstrations.
- [Model registry](../models/README.md) · [Dataset registry](../datasets/README.md) · [SHA-256 manifest](../SHA256SUMS.json).
- No hardware execution, no demonstrated victim-search, no validated safety gate. Continue out-of-family, noisy/dynamic, multi-course and physical validation before deployment.
