# v184–186 — Visibility-preserving active verification

**Research-only.** Native MuJoCo simulation of an instrumented rescue-marker
survey and return mission; no physical Go2 test, person detector, ROS 2/RAP/XR
deployment, original full rubble course, or new model training is claimed.
The existing v183 early blocked-point recovery is the baseline; v183's fixed
sequence is **not** reused as a weaker comparator. Inspired by execution
monitoring in [XR Harness](https://arxiv.org/abs/2612.26417) and local physical
grounding in [GroundedRUA](https://arxiv.org/abs/2612.41331); this is not a
reproduction of either framework.

## v184: locate why a second observation failed

The eight audited old rows are six occluded v183 adaptive missions
(two earlier development and four previously evaluated test rows) and the two
occluded old v182B alignment-development missions. Their original archives
remain untouched. All 144 originally selected RGB frames and board masks were
hash-checked and redetected with the frozen v174 gate. For every selected tick
we used its exact archived root position and quaternion to reconstruct the
three calibrated cameras in a static native MuJoCo model. We rendered each
camera with and without the known visual panel **only in an evaluator**.
The original root is exact; the rest of the robot is reconstructed at default
joint positions, so this is not full-state replay. Actual selected-camera mask
IoU between the original and reconstructed model was at least 0.9892 in all
144 observations; this supports camera visibility attribution, not contact
or dynamics attribution.

| Selected archived frame diagnosis | Count |
|---|---:|
| Already accepted by original frozen detector gate | 12 |
| No board pixels after hiding panel at the same reconstructed camera (FOV/self-view geometry) | 112 |
| Hidden-panel counterfactual passes gate, panel-present reconstruction does not | 17 |
| Decoded pose but frozen gate rejected | 2 |
| Decoded pose missing despite visible pixels | 1 |
| **Total** | **144** |

There were 28 failed selected-camera frames with a different camera passing
the gate at the same reconstructed root; that does not itself provide an
independent physical viewpoint. At every audited first planned station, at
least one hidden-panel camera passed the gate (actual camera gates: none).
At the second planned station, **none** of the three reconstructed cameras
passed even with the panel hidden. This is not a full continuous-yaw scan.
The third station supplied the original single-view evidence. Both earlier
active-alignment cases failed to get a gate-passing camera at their extra
station: hiding the panel restored the gate in 3/3 ticks of one case but 0/3
in the other. Thus merely yawing toward the target or weakening a threshold
would not address both mechanisms.

Evidence: [diagnostic summary](../evidence/rescue_visibility_v184/summary.json)
and `rows.json.gz`; all reconstructed segmentation masks are archived and
all newly rendered RGB/masks have hashes and counts. **0 native physics
steps** were added by this stage; 864 static RGB and 864 static segmentation
renders are separate from the previously measured 144 source-image receipts.

## v185: two pre-holdout development candidates

Both policies receive only measured range scans, observed occupancy memory,
estimated odometry, the three planned station locations, accepted RGB
evidence and elapsed time; the simulated target panel, marker truth,
segmentation and true robot pose never enter the mission policy.

Candidate **A** required an accepted report from the current last planned
station and completion of at least one three-camera scan cycle. It took the
median accepted target XY and built an **uncalibrated engineering margin** from
within-station estimate spread, pixel residual/marker-size scaling and a
6 cm odometry allowance. It enumerated 0.68/0.62 m extra goals along and near
the already-observed ray (0, ±12, ±24 degrees). It required known-free map
samples, the original inflated-grid and finite measured-LiDAR clearance,
guarded turn, enough expected separation from the source pose, target standoff
and estimated uncertainty-adjusted optical coverage. It preferred a closer
view along the successful ray, not a blind lateral/away move across unknown
occlusion. This is a visibility-preserving hypothesis, not a geometric
occluder map or calibrated probability of visibility. Upon arriving, it
selects the closest of the three available camera angles; only when needed
does it request a guarded pure-yaw adjustment. At most one extra station and
three extra images are allowed, **within** the same total 65 s/18 image cap,
2 Hz cadence, 18 s return-leg cap and unchanged v174 visual/physical
verification gates.

The first fresh paired development cohort (18500–18507) was eight matched
baseline/A scenarios:

| 8 development pairs | Baseline early recovery | A visibility ray |
|---|---:|---:|
| Strict positive report **and return** | 3/6 | 4/6 |
| Occluded strict positive | 0/2 | 1/2 |
| Valid positive reports, including those without return | 3/6 | 5/6 |
| Strict absent trials | 2/2 | 2/2 |
| Physical return qualification | 8/8 | 7/8 |
| False reported negative | 0/2 | 0/2 |
| Original native contact/grid safety failures | 0 | 0 |
| Actual selected RGB images | 115 | 111 |

A correctly reported occluded seed 18502 from an actual observed P4 frame
after physically approaching along the accepted ray. However, **blocked
seed 18505** produced a second valid report and then exhausted the unchanged
18 s return cap (actual terminal distance 0.578 m and speed 0.325 m/s);
therefore it is not a successful mission. The baseline returned, though
without a verified marker. This failure exposed additional travel as a return
budget liability when a prior navigation skill had not completed.

Candidate **B**, locked before any new test results, requires all originally
planned estimated station arrivals before allowing the optional extra
verification waypoint. This separates the optical experiment from
unresolved navigation recovery; it is not a claim of return-time certification.
A's source, lock, and all 16 physical development rows remain immutable.
B was rerun on all eight same development seeds (eight new native attempts;
the already measured A-development baseline rows were reused, not counted
again). B's active optical paths were unchanged when admitted, and the
blocked candidate that formerly missed return now abstained and physically
followed the original baseline.

| 8 development pairs | Baseline early recovery | B qualified visibility |
|---|---:|---:|
| Strict positive report and return | 3/6 | 4/6 |
| Occluded strict positive | 0/2 | 1/2 |
| Valid positive reports | 3/6 | 4/6 |
| Strict absent trials | 2/2 | 2/2 |
| Physical return qualification | 8/8 | 8/8 |
| False reported negative | 0/2 | 0/2 |
| Original native contact/grid safety failures | 0 | 0 |
| Actual selected RGB images | 115 | 113 |

The other occluded development seed 18506 physically reached the extra point
and correctly decoded marker ID 7 in all three images; visible board area
increased from 830 to 4,773–4,808 pixels, but the original 1 px pose RMS gate
rejected them (1.287, 1.515, 1.447 px). The gate was **not** weakened.
This identifies a separate pose-quality/obliqueness issue despite stronger
framing, not a locomotion or decoding failure.

Candidate A: [lock](../evidence/rescue_active_v186/lock.json),
[summary](../evidence/rescue_active_v186/development_summary.json).
Candidate B: [lock](../evidence/rescue_active_qualified_v186/lock.json),
[summary](../evidence/rescue_active_qualified_v186/development_summary.json).

## v186: new independent matched trial

B was frozen at its separate lock before the independent seed cohort
18600–18615 was run. All 16 baseline/B pairs are newly executed from normal
initial origin with the same physical simulator, sensors, fixture seeds,
frozen PPO/navigation stack, mission and visual gate. They are distinct from
the earlier seed-18300 cohort and both development candidates, but drawn from
the **same fixture generator**. The four test cases per kind are not a broad
domain-shift benchmark.

| 16 independent matched pairs | Baseline v183 early recovery | B qualified visibility |
|---|---:|---:|
| Strict positive report **and return** | 7/12 (58.3%) | 11/12 (91.7%) |
| Clear positive | 4/4 | 4/4 |
| Physically blocked first station | 3/4 | 3/4 |
| **Visually occluded** | **0/4** | **4/4** |
| Strict absent (3 actual stations + return + no report) | 4/4 | 4/4 |
| Overall strict rubric | 11/16 | 15/16 |
| Actual return qualified | 15/16 | 15/16 |
| False reports on absent targets | 0/4 | 0/4 |
| Native numeric-valid runs | 16/16 | 16/16 |
| Original contact/grid safety failures | 0 | 0 |
| Actual selected RGB frames | 237 | 229 |
| Native 2 ms steps | 301,650 | 302,600 |
| Conditional report error median | 1.260 cm (n=7) | 1.300 cm (n=11) |
| Conditional report error P95 | 2.255 cm (n=7) | 2.069 cm (n=11) |

The paired difference is four strict gains and zero strict losses; all seven
old positive successes and all four absent successes are retained. The
candidate admitted and selected exactly four extra goals, actually reached
each one, and received a valid independent second report from the first extra
camera image each time. All four blocked episodes abstained, retaining the
original recovery. Both arms failed the return rubric on blocked seed 18605
(actual terminal distance 0.405 m, speed 0.170 m/s); that failure is not a new
candidate regression. The original contact/grid safety rubric is not a
certified physical safety guarantee.

All four occluded pairs used the same maximum budget, but actual image counts
were 18 baseline vs 16 candidate. The independent physical separation is
calculated from actual archived detection-transition positions in the
evaluator (required ≥0.25 m); neither those true positions nor the actual
segmentation area is given to runtime.

| Occluded independent seed | Baseline / B elapsed (s) | Physical view separation (m) | Actual board pixels P3 → P4 | World XY error (cm) |
|---|---:|---:|---:|---:|
| 18602 | 37.5 / 38.4 | 0.400 | 907 → 3,892 | 1.300 |
| 18606 | 38.1 / 38.3 | 0.408 | 624 → 3,055 | 0.793 |
| 18610 | 37.5 / 38.6 | 0.403 | 966 → 4,955 | 1.520 |
| 18614 | 37.9 / 37.6 | 0.415 | 953 → 4,462 | 1.484 |

The median elapsed change across all pairs was 0 s; for the four occluded
pairs it was +0.55 s. This is not a timing reduction claim. Conditional errors
compare different counts of successful reports, not the error of all targets.
The 0/4 to 4/4 improvement is encouraging controlled evidence for these
fixtures only, with a small sample. No default strategy is promoted by this
experiment.

[Independent summary and pair receipts](../evidence/rescue_active_qualified_v186/test_summary.json)
· [Archive-only gate failure audit](../evidence/rescue_active_qualified_v186/gate_failure_audit.json)

![First independent occluded success, actual native trajectories and selected RGB](../assets/rescue_active_v186_paths.png)

## Work accounting and reproducibility

| Stage | New native physical runs | New native physical steps | Actual dynamic selected RGB / segmentation |
|---|---:|---:|---:|
| v184 archived static camera diagnosis | 0 | 0 | 0 / 0 (864 + 864 new static renders separately) |
| v185 A development | 16 | 298,650 | 226 / 226 |
| v185 B revised development | 8 | 150,150 | 113 / 113 |
| v186 new independent matched trials | 32 | 604,250 | 466 / 466 |
| **Total** | **56** | **1,053,050** | **805 / 805** |

All 56 new native runs were numerically valid without warnings. No old run
is counted again; no replay generated a new physical outcome; no gradients
or policy weights were added. Static diagnostic and raw gate redetections
are separate from these counts. All selected physical-run RGBs, board masks,
root histories, control traces, active candidate decisions and actual
verification receipts remain archived. The plot uses the first improved
held-out occluded seed in order (18602), not the best result.

Use the existing pinned benchmark assets and environment (MuJoCo 3.3.7,
OpenCV 4.13, NumPy 2.3.5, original ONNX policy); on a supported headless
renderer run from the repository root:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
python -m training_public.rescue_visibility_v184 --cache .asset_cache --out evidence/rescue_visibility_v184 --workers 3
python -m training_public.rescue_mission_v186 --cache .asset_cache --out evidence/rescue_active_v186 --split development --workers 3
python -m training_public.rescue_mission_qualified_v186 --cache .asset_cache --out evidence/rescue_active_qualified_v186 --reference evidence/rescue_active_v186 --split development --workers 3
python -m training_public.rescue_mission_qualified_v186 --cache .asset_cache --out evidence/rescue_active_qualified_v186 --reference evidence/rescue_active_v186 --split test --workers 3
python -m training_public.rescue_active_report_v186 --evidence evidence --plot assets/rescue_active_v186_paths.png
python -m unittest discover -s tests -p 'test_rescue_active_v186.py' -v
```

The shipped B lock references the preserved A development archive/hash; use
the same pinned assets, library versions and deterministic simulation setup
for rerun. For another environment or experiment, use separate output
directories rather than overwriting the frozen published evidence. Renderer
pixel hashes can be sensitive to the GPU/graphics implementation.

**Next research decision:** prioritize pose quality and calibrated uncertainty,
not more Agent complexity. The v185 failure with all three detections decoded
but pose-RMS rejection needs incidence-angle and partial-occlusion analysis,
using the accepted-marker orientation and uncertainty in a future candidate.
The return admission is deliberately coarse; a measured return-time budget
under blocked routes would be a separate qualification. Validate new
occlusion geometries, station arrangements, map/odometry disturbances, and
strict absent stress before any default strategy change. The current result
does not solve the 9 cm terrain strip, complex rubble, or real-world person
search/rescue.
