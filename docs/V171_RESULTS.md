# v169–v171: virtual pan versus spatial observation opportunity (research only)

## Question and protocol

The preceding native camera experiment exposed a serious coverage gap: on the same 12 target-present routes, 12/12 had an actual front-facing full projected view at some point, 12/12 would have had ≥80% full projected target area in the **offline-only** obstacle-hidden rendering, but 2/12 achieved that visibility in the actual rendered scene. This is not an image-resolution-only problem. Here we distinguish angular coverage, physical scene occlusion, and rejection of valid/invalid poses.

All runs use the same original physical layout generator, 72 noisy range rays, censored occupancy, .55 m planning clearance and original live guard, frozen PPO, 38 s deadline and physical goal tolerance .35 m. We do not alter navigation using detected markers, actual obstacle locations or simulator pose. Visual-only marker tiles and occluder retain group4/5, noncollision; the navigation ray mask is group0 only. The front optical mount is [.36,0,.08] m in the body frame; the virtual pan uses three actual optical transforms at 0°, +65°, −65°, same optical center, 60° vertical FOV, real robot mesh remains visible (debug group3 and sites excluded as v168). Three native renders per sampled 0.5 s simulation time, each with actual RGB, actual segmentation and evaluator-only obstacle-hidden segmentation. These are hypothetical virtual optical directions, not an assertion that a real pan mechanism or three cameras exist.

The observer receives only actual RGB, estimated planar odometry and fixed view orientation. The camera-relative CV vector [x,y,z] is converted to body [z,−x,−y] and rotated by the known optical yaw before translating by the mount, then rotated by **estimated** body yaw to world XY. A separate evaluator receives the native camera transform for relative/position error and full projected visibility. It never enters the runtime detector/report input. Raw pose conditional diagnostics do not change any runtime gate; the original locked v165 full RGB gate remains SHA `87380590b8d3e5718a8cae87e20ac15108dffb411d5989513d29bf17f09ddd34`.

Three report arms use the same actual images:
- **Front 2 Hz:** front only.
- **Cyclic pan 2 Hz:** fixed repeating front, left, right; one image per tick, equal capture budget and no oracle view selection.
- **All 6 Hz:** all three virtual views each tick, 3× image budget, upper-bound observation arm (not proof of a real-time implementation).

Eight development layouts 16900–16907 are evaluated twice with standalone forward camera vs added pan cameras. Physical trajectory, observations and commands are hashed as in v168. Lock independent 20 layouts 17100–17119 and robot seeds +1290 before any results, marker type crossed with all four map families; 12 present and 8 absent. Verified original and locked protocol SHA `b5c4028270912740c1765feb1910330b3af83fb68f50ac2c96f583077626f561`. Candidate marker placement uses the same v168 recipe with fresh seed, never the observed trajectory. Negative near-code patterns are not targets.

## Static spatial-viewpoint oracle (not a trajectory or navigation policy)

Use the known axis-aligned boxes and original workspace boundary at 0.55 m exclusion to calculate connected grid distances from the predeclared sampled start and original goal, with the same no-corner-cutting diagonal adjacency. If no original start-to-goal grid path exists, keep the case as infeasible. Among grid cells with finite distances from both sides, allow paths no more than 2 m longer than the direct grid path. Candidate body-to-marker planar distance [.80,3.35] m and front-facing constraint. For this **offline evaluator only**, face the known marker and rank using an analytic center ray against original physical obstacle boxes and the visual occluder, then shortest grid detour and stable cell index. Up to eight distinct (≥.30 m separation) candidates; this is a finite sampled opportunity test, not an exhaustive upper bound.

At those candidate poses, set a separate MuJoCo data instance to nominal body height .34 m and original default joints, call `mj_forward` (no dynamics integration), then render actual RGB and masks with all physical obstacles and optical robot meshes. Preserve all tested candidate outcomes and obstacle-contact/numeric receipts. The fictitious static known camera position is supplied only to the offline report so world-coordinate accuracy is **not** an odometry result. No actual robot reached these viewpoints; no known target or map is passed into navigation.

The additional raw-pose audit replays the exact 72 locked static test images once; it requires RGB and both segmentation hashes and original locked accept/reject to match. It records raw IPPE poses and why the frozen gate rejected them. Those are repeat render receipts, not independent scenes or extra dynamics.

## Results

| Stage | Actual normal-origin dynamics attempts | Native 2 ms steps | RGB renders | Segmentation renders |
|---|---:|---:|---:|---:|
| v169 development paired front/pan | 16 | 256,700 | 2,064 | 4,128 |
| v171 independent dynamic pan | 20 | 315,950 | 3,810 | 7,620 |
| Primary total | 36 | 572,650 | 5,874 | 11,748 |
| v170 static candidate development | 0 | 0 | 40 | 80 |
| v171 independent static candidates | 0 | 0 | 72 | 144 |
| Static positive raw-pose repeat | 0 | 0 | 72 | 144 |

All 36 primary dynamics receipts are numerically valid, no gradient updates. The static candidates use actual native render/forward calls but **zero** dynamics steps. In v169, all eight paired routes have identical sampled physical, range, odometry, command and terminal receipts; every front RGB and both segmentation hashes also match (516 front captures). Both arms have 5/8 goals, 3/8 timeouts. Development: front 2/6 positive scenes reported, fixed cyclic 3/6, all 3/6. There are zero reports on its two target-absent scenes, and no change to policy.

### Locked independent dynamic test

| Metric | Front 2 Hz | Cyclic 2 Hz | All 6 Hz |
|---|---:|---:|---:|
| Captured images | 1,270 | 1,270 | 3,810 |
| Any marker pixels per present scene | 6/12 | 11/12 | 11/12 |
| Full front-facing projection | 11/12 | 12/12 | 12/12 |
| Obstacle-hidden evaluator-only qualification | 11/12 | 12/12 | 12/12 |
| Actual sufficiently unobscured full projection | 1/12 | 8/12 | 8/12 |
| Qualified frames | 2 | 24 | 70 |
| Reports among qualified frames | 0/2 | 10/24 | 25/70 |
| Present scenes reported | 0/12 | 3/12 | 6/12 |
| Present scene report **and** actual physical goal | 0/12 | 2/12 | 5/12 |
| Absent scenes reported | 0/8 | 0/8 | 0/8 |
| Absent frames reported | 0/506 | 0/506 | 0/1,518 |
| First report relative position error P95 | n/a | 8.94 cm (n=3) | 8.21 cm (n=6) |
| First report world XY error median / P95 | n/a | 8.96 / 9.50 cm (n=3) | 1.71 / 9.41 cm (n=6) |

All arms use the same physical trajectories: 13/20 reached the unchanged goal, 7/20 timed out, zero obstacle contact/fall/out-of-bounds for this cohort. Seven of the 12 positive scenes reached their physical goal. These are simulated navigation results, not actual rescue success. Only the cyclic arm has equal image budget. It gains three report scenes over front only with no matched report losses; all-three gains another three at 3× image budget, without increasing the count of geometrically qualified scenes. This identifies temporal sampling/detector pose acceptance as remaining issues after gaining off-axis visibility. The scene Wilson 95% intervals for front, cyclic and all positive reports are 0–24.25%, 8.89–53.23%, 25.38–74.62%. No observed absent-scene reports does not establish zero risk (Wilson upper 32.44%); within-route frames are correlated.

Cyclic first reports occur at 26.0 s (17105, left, TIMEOUT), 12.5 s (17107, left, REACHED) and 28.0 s (17109, right, REACHED). All-view adds three physical-goal routes (17100 at 10.0 s, 17108 at 12.0 s, 17111 at 16.0 s, all left). These genuine moving-camera observations are not merely initialized-pose reports. But sparse scene counts, virtual optics and conditional errors do not validate real-world localization. For the three cyclic scenes the exact-camera-pose offline XY error median is 4.54 cm, while estimated XY median is 8.96 cm; the difference is not an error decomposition by subtracting scalar norms.

### Static observation opportunity, not route execution

Development: 6 positives, 5/6 direct clearance-grid feasible, all five have candidate qualification, 4/6 locked report. Locked test: 12 positive, 9/12 direct clearance-grid feasible; the remaining 3 (17102, 17106, 17110, original stagger cases) are genuinely infeasible within **this grid and fixed margin**, not erased. All nine feasible scenes have some analytic clear center-ray candidates and at least one actual static candidate qualified in the sample (46 qualified across the 72 actual images; zero obstacle-contact and all 72 numerically valid at static configuration). At least one qualified sampled point for each of the nine is on a shortest grid route within floating-point tolerance; this does not guarantee the physical robot can follow that route. Only 3/12 scenes yield any locked static pose report. Scene 17101 has a qualified static viewpoint but never a dynamically qualified view even in all-pan; it physically times out and remains a useful navigation diagnostic. The other eight spatially feasible cases already had a dynamically qualified pan view, so broad extra viewpoint detours are not yet the first priority.

Exact static positive raw-pose replay: all 72 RGB and both mask hashes plus locked decisions equal. Among the 46 actually qualified static candidates, 32 provide a raw positive-depth pose (9 feasible scenes) versus 11 accepted by the frozen gate (3 scenes). All 21 rejected raw poses fail the reprojection RMS ≤.25 px check, none fail the border check. Raw relative position errors: median .92 cm, P95 6.07 cm, max 10.53 cm; locked median .94 cm, P95 3.99 cm, max 5.69 cm. This is a real recall–precision tradeoff in this positive-only conditional sample, **not** authorization to relax the gate: no static negative raw-pose calibration was done and there are only nine positive scene groups. A future independent calibration needs both positive and hard negative scenes and a locked error/false-report rule, not tuning on these held-out observations.

## Judgment

A hypothetical 2 Hz pan improves observed full-marker opportunity and yields two genuine joint report-plus-goal simulations at equal image budget. More images improve report count but do not solve the remaining unqualified map cases; the 6 Hz arm is not claimed as real-time or hardware-capable. The static oracle establishes that path geometry is not the only bottleneck: pan already produces qualified views in eight of the nine grid-feasible positive cases, and the uniform reprojection threshold rejects 21/32 valid raw poses in the positive static conditional diagnostic. Prioritize independent domain-aware qualification of the optical report and a **causal, equal-budget** capture strategy based only on previously observed images/pose, with fixed negative scene stress; keep original physical navigation unchanged. For the 17101-style timeout, pursue sensor-only route/coverage selection after qualifying reports; do not feed known target pose or offline map into the running robot. Do not lower .55 m physical planning margins for the three infeasible grid cases or infer real rescue readiness.

## Evidence and reproduction

```bash
python -m pip install -r requirements-training.txt -r requirements-marker.txt
python -m benchmark.fetch_assets --cache .asset_cache
export MUJOCO_GL=egl MESA_SHADER_CACHE_DIR=/tmp/go2_marker_mesa
for split in old_audit development oracle_development test oracle_test; do
  python -m training_public.rescue_marker_pan_v169 --cache .asset_cache \
    --split "$split" --out evidence/reproduced_pan --workers 4
done
python -m training_public.rescue_marker_pan_static_diagnostic_v171 \
  --cache .asset_cache --path evidence/reproduced_pan
python -m training_public.rescue_marker_pan_analysis_v171 \
  --path evidence/reproduced_pan --montage /tmp/pan_examples.png
python -m unittest discover -s tests -p 'test_rescue_marker_pan_v171.py' -v
```

Source, fixed seeds, actual sampled RGB/masks and per-image hashes/pose/visibility, raw positive static duplicate diagnostic and per-scene physical status are archived under `evidence/rescue_marker_pan_v171/`. The montage distinguishes the unvisited static viewpoint on one timeout from an explicitly selected actual pan gain. It uses actual archived images at labeled sample times, not fabricated scenes. No private data, real people or new third-party weights. See original calibrated fiducial reference [Garrido-Jurado et al.](https://doi.org/10.1016/j.patcog.2014.01.005); this experiment does not claim a new detector or reproduce an external rescue paper.

### Actual selected replay video

[Selected 17107 native replay](../assets/rescue_marker_pan_v171_replay.mp4) is the independently locked oblique-marker route with a cyclic-pan report at 12.5 s and physical goal reached. It was replayed from the identical normal origin and validated against the archived trace, physical receipt, outcome and every RGB/mask hash. The 58 actual 2 Hz composite frames (no interpolation) show all virtual view directions and yellow cyclic selection, with per-view locked reports. The selected replay is **one additional non-independent** normal-origin simulation, 14,340 native 2 ms steps, 174 actual RGB and 348 segmentation renders. No extra independent success is claimed. Reproduce with:
```bash
python -m training_public.rescue_marker_pan_replay_v171 --cache .asset_cache \
  --path evidence/reproduced_pan --video /tmp/pan_replay.mp4
```
