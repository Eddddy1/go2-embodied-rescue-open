# SupportPerception v0.2 — measured near-ground depth plus horizontal LiDAR

## Scope and design

The released checkpoint is an independent, project-owned CPU-trainable MLP over measured virtual sensor features, not an update to the previous RGB checkpoint. The v0.1 2D horizontal ray plane misses low rubble and floor edges. The v0.2 virtual rig casts 3 near-ground slanted depth fans (18 longitudinal × 9 lateral directions per corridor, 486 rays) at ±0.48 rad and centre, 72 horizontal LiDAR rays, and one downward reference ray. This is a proposed sensor contract for simulation, **not a demonstrated Go2 hardware sensor suite**. No RGB is used in v0.2. The sensor frame is yaw-aligned with the platform; roll, pitch, robot body occlusion, motion blur, material reflectance and real terrain geometry are not simulated. This is static snapshot classification, not a navigation or footstep controller.

The measured ground reference (clamped 0.24–0.45 m with nominal .34 m fallback when measurement fails) comes from native MuJoCo raycast under the virtual base. Slanted directions are computed using sensor extrinsics and that measured reference; features contain height above measured ground plane, valid flags and sensor-derived local statistics, plus local horizontal ranges and reference quality. A shared per-corridor MLP (421 inputs, 96 and 48 hidden units, 3 classes) is trained from scratch using AdamW and weighted cross entropy; the horizontal-only ablation uses the same architecture shape with 36 input features and reference measurement. It is trained and calibrated on the same scene split.

The label oracle uses procedural platform boundaries, an internal rectangular missing-support hole, randomly located low/tall rubble blocks and an independent sampled corridor grid (0.25–0.90 m ahead, ±0.16 m width; obstacle margin .015 m). Block intersections are unsafe; missing support is unknown; otherwise supported. Label geometry is **not** presented to either classifier. The ray directions intentionally cover the prospective corridor (a known geometric design prior); samples report actual ray intersections, not queried ground-truth heights at label-grid coordinates. World position, yaw and geometry are used solely to construct the sensor view in MuJoCo. Scene ID and sampling mode are receipt fields excluded from feature extraction. Oracle labels are used for supervised targets and pose stratification only. Nominal support height is not provided as ground truth to the model. These controls avoid direct target leakage, but sampling is deliberately hazard-enriched and the same box/hole scene family is shared among disjoint layout groups. Therefore performance does not demonstrate out-of-family generalization or realistic hazard prevalence.

## Data and training protocol

| Split | Layout groups | Frames | Unsafe | Supported | Unknown |
|---|---:|---:|---:|---:|---:|
| Training (510–521) | 12 | 2,160 | 1,630 | 2,008 | 2,842 |
| Calibration (610–613) | 4 | 720 | 524 | 667 | 969 |
| Independent test (710–715) | 6 | 1,080 | 910 | 997 | 1,333 |
| Fresh stress (810–815) | 6 | 1,080 | 858 | 1,014 | 1,368 |

Nominal data uses 4 mm Gaussian range noise, 3% independent ray dropout and ±2.5 cm sensor-height jitter. Each split owns fresh scene seeds; poses sample interior, approach-to-rubble, outer edge, and internal hole. Each frame gives 3 correlated labels, not 3 independent traversals. Calibration selects one supported-probability threshold maximizing recall under unsafe and unknown false-support rates each ≤2.5%. Rejected supported argmax is reported unknown; unsafe argmax is retained. Test remains inaccessible until this threshold is fixed. The stress set is a separate layout group generated only after both models and thresholds were frozen: 12 mm range noise, 15% independent ray dropout and ±5.5 cm height jitter. Neither the nominal test nor stress set was used for threshold selection.

## Actual results

| Metric | Horizontal-LiDAR ablation | Depth + LiDAR | Depth + LiDAR, stress |
|---|---:|---:|---:|
| Calibration threshold | .9050 | .9999 | frozen .9999 |
| Supported recall | 42/997 (4.21%) | 671/997 (67.30%) | 403/1,014 (39.74%) |
| Unsafe false-supported | 24/910 (2.64%) | 21/910 (2.31%) | 34/858 (3.96%) |
| Unknown false-supported | 40/1,333 (3.00%) | 14/1,333 (1.05%) | 19/1,368 (1.39%) |
| Supported precision | 42/106 (39.62%) | 671/706 (95.04%) | 403/456 (88.38%) |
| Accuracy | 52.96% | 86.11% | 75.65% |

The nominal depth model meets the two aggregate held-out false-support targets on these static procedural layouts while materially increasing supported recall over the same-data horizontal-LiDAR ablation. It also has a higher recall than the previous v0.1 7.22% result, but v0.1 had different sensor inputs and data and is **not a paired comparison**. The .9999 gate was selected on calibration only, where recall was 460/667 (68.97%), unsafe false-supported 13/524 (2.48%), unknown false-supported 12/969 (1.24%). Nominal held-out unsafe false-supported varies by scene (0.60–4.76%); the global rate does not imply per-scene compliance.

### Failures and overfitting symptoms

Depth weighted training CE fell from 0.4219 to 0.0000418 in 65 epochs, while the uncalibrated nominal test argmax had unsafe false-supported 61/910 (6.70%), unknown false-supported 42/1,333 (3.15%), and supported recall 973/997 (97.59%). This almost-zero training loss and the extremely high required threshold indicate strong train fit and overconfident scores; neither .9999 nor the empirical error rates are calibrated safety guarantees. Under the frozen stress run, unsafe false-supported rose to **3.96%, above the 2.5% target**, and recall fell to 39.74%. No model/threshold was tuned after observing that failure. The model cannot be the sole support gate or be used as evidence of deployable safety. A practical follow-on must improve noise robustness and explicit invalid-depth handling, add varied pitch/roll and physically modeled camera mounting/occlusion, collect new geometry families and actual robot data, and validate dynamic traversal/recovery separately.

## Reproduction

From root, install public training dependencies (`pip install -r requirements-training.txt`) and matplotlib for optional diagrams. The virtual scene uses native MuJoCo procedural geoms only; no robot meshes, external PPO policy, private contest data, or third-party checkpoint is needed for this experiment.

```bash
python -m training_public.support_v02 generate --data training_runs/support_v02_data
python -m training_public.support_v02 train --data training_runs/support_v02_data --output training_runs/support_v02_run
python -m training_public.support_v02_stress --data training_runs/support_v02_stress --output training_runs/support_v02_stress_results.json --models training_runs/support_v02_run --evidence training_runs/support_v02_run/support_v02_results.json
python -m unittest discover -s tests -p test_support_v02.py
python -m training_public.support_v02_plot --results evidence/support_v02_results.json --stress evidence/support_v02_stress_results.json --output training_runs/support_v02_curves.png
```

Weights are no-pickle numeric NPZ files, including normalization statistics, validated against a strict state-dict schema. Use `training_public.support_v02_inference.load_support` and `classify` with the threshold and sensor contract in evidence. Raw full metrics, calibration grid, scene receipts, dataset hashes and checkpoint hashes are in `evidence/support_v02_results.json`, and stress results are separately in `evidence/support_v02_stress_results.json`. The visualization is `evidence/support_v02_curves.png`. All three v0.2 unit tests passed. Data can be regenerated; no raw private datasets are distributed. New source and project-trained weights under the repository Apache-2.0 license.
