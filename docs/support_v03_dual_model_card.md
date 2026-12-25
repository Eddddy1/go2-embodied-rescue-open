# v0.3 dual-view follow-up: redundant reference and native multi-view depth

**Aggregate stress error target met in one independent simulated test; per-scene and interval safety criteria not all met.** This is a sensor-contract change and separate research checkpoint, not a drop-in replacement or real-robot safety assertion.

## Sensor contract

After the primary single-view v0.3 candidate failed the independent stress test, this follow-up adds two actual separately positioned virtual depth fans at body-frame mounts (0.17, −0.13, 0.10) m and (0.17, +0.13, 0.10) m. Both fans use a common measured reference estimated from three downward native raycasts inside the rig footprint, correcting known reference mount offsets in the gravity-aligned frame; reference is valid when at least two returns are available. All scene returns come from real MuJoCo raycasts. Each sensor mount transforms with roll/pitch, and body-attached self-occluding geometry invalidates native self-hits. The same noise, dropout, jitter and occluder probability settings as primary v0.3 are used.

The two separately measured per-target depth arrays fuse by taking the valid union; a measured high positive return (>0.045 m) overrides near-ground, otherwise a low return (<−0.06 m) overrides near-ground, otherwise average valid heights. This is a conservative, sensor-only heuristic. The input to the shared robust MLP and geometric gate is the fused height/validity array, horizontal ranges and redundant measured reference. No scene oracle labels, pose, geom names, sampling-mode or world heights enter the feature tensor. The rig is a hypothetical virtual steerable gravity-aligned scanner, not an existing mounted Go2 sensor configuration. Sensor cost is increased: two 486-ray fans and three reference rays, alongside the horizontal sensor. Real-time hardware availability, pitch/roll estimation accuracy, real calibration/extrinsics and body occlusion are **not verified**.

For direct comparison, the original single-view depth and reference are captured at each exact simulated state; frozen v0.2 robust and primary v0.3 use those original single-view measurements, while the candidate uses the two additional fans. Thus the comparison is matched scene/pose/state with intentionally different sensor observations, **not an architecture-only ablation**. Existing model weights/thresholds are untouched.

## Frozen experimental protocol

All new groups are disjoint from the primary v0.3 and all previous v0.2 train/calibration/test seeds. Test files were generated only after primary dual checkpoint, gate and threshold were selected using the new calibration groups.

| Split | Seeds | Frames | Unsafe | Supported | Unknown |
|---|---|---:|---:|---:|---:|
| Train nominal | 1910–1921 | 1,800 | 1,463 | 1,630 | 2,307 |
| Train stress | 2010–2021 | 1,800 | 1,330 | 1,735 | 2,335 |
| Cal nominal | 2110–2115 | 900 | 741 | 809 | 1,150 |
| Cal stress | 2210–2215 | 900 | 672 | 853 | 1,175 |
| Test nominal | 2310–2317 | 1,200 | 884 | 1,188 | 1,528 |
| Test stress | 2410–2417 | 1,200 | 872 | 1,174 | 1,554 |

The learning architecture, class weights, dropout, optimization and strict gate search are the same as primary v0.3. Selection criterion uses both per-scene empirical unsafe/unknown false-support <=2.5% and pooled naive Wilson upper <=2.5% on both calibration regimes. Selected **epoch 20**, threshold **.97**, coverage >=65%, fewer than 2 positive height hits (>0.055 m), fewer than 4 negative hits (<−0.075 m), valid reference. Calibration nominal recall 528/809 (65.27%), unsafe 6/741 (0.81%), unknown 1/1150 (0.09%); stress recall 368/853 (43.14%), unsafe 3/672 (0.45%), unknown 6/1175 (0.51%).

Actual sensor reliability on fresh pose sets:

| Measured field | Single nominal | Dual nominal | Single stress | Dual stress |
|---|---:|---:|---:|---:|
| Valid depth | 83.90% | 94.76% | 72.08% | 90.62% |
| Valid reference | 97.00% | 99.83% | 85.33% | 93.25% |

Native self-hits were 60,712 single / 77,920 dual nominal and 69,946 single / 92,738 dual stress, with larger ray count for dual; exact per-layout ray totals and valid fractions are in the evidence. Validity enhancement is measured, not an oracle geometry lookup.

## New matched test results

| Nominal | v0.2 robust single | v0.3 primary single | v0.3 dual strict |
|---|---:|---:|---:|
| Supported recall | 705/1188 (59.34%) | 669/1188 (56.31%) | 781/1188 (65.74%) |
| Unsafe false-support | 11/884 (1.24%) | 12/884 (1.36%) | 6/884 (0.68%) |
| Unknown false-support | 9/1528 (0.59%) | 11/1528 (0.72%) | 1/1528 (0.07%) |

| Stress | v0.2 robust single | v0.3 primary single | v0.3 dual strict |
|---|---:|---:|---:|
| Supported recall | 535/1174 (45.57%) | 442/1174 (37.65%) | 468/1174 (39.86%) |
| Unsafe false-support | 26/872 (2.98%) | 17/872 (1.95%) | 13/872 (1.49%) |
| Unknown false-support | 13/1554 (0.84%) | 16/1554 (1.03%) | 8/1554 (0.51%) |

The dual strict model improves aggregate unsafe false-support relative to both frozen comparison models; stress recall is higher than primary v0.3 single but lower than v0.2 robust by 5.71 percentage points. Same dual model confidence-only at .97 has stress recall 497/1174 (42.33%), unsafe 17/872 (1.95%), unknown 11/1554 (0.71%). The geometry gate rejects 29 more true-supported corridors while preventing 4 unsafe and 3 unknown false-support events.

### Statistical uncertainty and failures

Independent nominal strict unsafe false-support naive Wilson 95% interval [0.31%, 1.47%]; scene bootstrap [0.24%, 1.09%], worst scene 1.80%. Stress unsafe false-support naive Wilson [0.87%, **2.53%**], scene-cluster bootstrap (4,000 resamples) [0.91%, 2.07%]; worst scene **2.91%**, still above the per-scene target. Stress supported recall cluster interval [35.80%, 43.26%]. Therefore one fresh aggregate headcount is below 2.5%, but the per-scene goal and naive Wilson upper criterion did not both generalize. Few scene groups, correlated corridors and synthetic layout family limit these intervals and prevent operational safety conclusions.

A pre-test secondary pooled-empirical diagnostic was selected solely on calibration (.805 threshold with the same measured gate), not using fresh test results. Nominal recall 1103/1188 (92.85%), unsafe 14/884 (1.58%), unknown 5/1528 (0.33%); stress recall 920/1174 (78.36%), unsafe 38/872 (**4.36%, FAIL**), unknown 22/1554 (1.42%). It illustrates the recall/safety tradeoff and is not the chosen strict configuration. No thresholds were retrospectively changed.

## Reproduction and artifacts

Generate and train primary first, preserving its run directory for same-pose comparison. Then:

```bash
python -m training_public.support_v03_dual generate_fit --data training_runs/support_v03_dual_data --output training_runs/support_v03_dual_run
python -m training_public.support_v03_dual train --data training_runs/support_v03_dual_data --output training_runs/support_v03_dual_run
python -m training_public.support_v03_secondary select --data training_runs/support_v03_dual_data --output training_runs/support_v03_dual_run
python -m training_public.support_v03_dual generate_test --data training_runs/support_v03_dual_data --output training_runs/support_v03_dual_run
python -m training_public.support_v03_dual test --data training_runs/support_v03_dual_data --output training_runs/support_v03_dual_run --primary training_runs/support_v03_run
python -m training_public.support_v03_secondary test --data training_runs/support_v03_dual_data --output training_runs/support_v03_dual_run
python -m unittest discover -s tests -p test_support_v03_dual.py
```

Strict numeric NPZ `models/support_v03_dual_weights.npz` uses the same shared architecture loader as primary v0.3. `training_public/support_v03_dual_inference.classify_dual` accepts separate measured view arrays ([2,B,3,18,9,2]), horizontal range array, measured redundant reference, fixed gate and confidence threshold. `evidence/support_v03_dual_results.json` includes full numeric train loss/calibration curves, receipts/hashes, all confusion matrices, per-scene results and intervals; `evidence/support_v03_dual_secondary_results.json` retains rejected empirical diagnostic. All four dual tests passed. Raw datasets are reproducible native MuJoCo datasets, not private competition datasets. Source and project-trained weights use Apache-2.0; no external assets required. Further work: physically feasible sensors, real extrinsic calibration and latency, geometry beyond box/hole platforms, dynamic navigation and independent fail-safe validation. No real robot rollout or deployment safety verified.
