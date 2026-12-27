# v166–v168: native moving-camera rescue-marker observation (research only)

## Question and boundaries

Can the static RGB-only, 24 cm instrumented rescue marker from v165 be observed and reported along the existing, physical Go2 MuJoCo navigation trajectories? This is a virtual fixed-camera observation benchmark, not human/victim identification, search autonomy, real-world localization, or a qualified rescue robot. The marker is nonphysical visual instrumentation: no collision, no contributions to the original group-0 range rays, no control authority. No trained parameters, hardware commands, extra terrain intervention, or default controller promotion.

The navigation policy is unchanged: v64 procedural layouts, v82 censored occupancy, original 72 noisy ranges, original live guard / fixed clearance, frozen public PPO locomotion, 38 s deadline and actual 0.35 m physical goal tolerance. The marker does not replace the goal. Each scene has a deterministic marker placement from the scene seed and obstacle geometry before any trajectory is run. The detector sees only actual 320×240 RGB (or the unchanged 64×64 counterpart) and fixed calibration; world XY is a separate estimated-odometry report, not simulator truth. At each 0.5 s observation, render native RGB and two segmentation variants; masks and native camera pose are offline evaluator evidence only. The two segmentation variants include the rendered scene and an obstacle/panel-hidden version, and the latter is never exposed to the detector.

## v166: matched noninterference and optical failure

The original scene, visual-only augmentation with the observer disabled, and visual-only augmentation plus observation use the same four fresh layouts and matched robot/range seeds. Compare physical outcomes, duration, odometry error, noised and clean scan trace, planned command trace, sampled qpos/qvel/ctrl trace at each 20 ms controller iteration, native step counts and numeric receipts. All four triplets have identical matched receipts (no claims about unsampled substeps). There are two physical goal successes and two timeouts in each arm. The initial camera was placed at body x=.22 m, z=.06 m, and all geom groups / debug sites were rendered. Native images show a virtual robot mesh/collision overlay across the optical view. The old visibility fraction (visible / clear segmentation) can be misleading when both masks share view clipping or self-occlusion; a separate projected full-square metric is introduced below.

## v167: optical contract correction

Native transformed mesh vertices show the five visual base meshes extend to body x=.331958 m. The new camera mount x=.36 m, z=.08 m has .028042 m of forward clearance beyond that measured extent; a real bracket is not modeled. The RGB observer disables group-3 collision proxy graphics and visualization-only sites while preserving actual robot visual meshes (group 2), physical obstacles, and marker tiles. The scene physics, camera intrinsics (60° vertical FOV), locked detection gates, policy, robot/range seeds and marker location stay fixed. The optical correction is a combined intervention (mount and render configuration), not evidence separating the two effects.

Eight independent development layouts pair prototype and corrected optical cameras on actual trajectories. Freeze corrected optical contract as a geometrically interpretable virtual sensor before the 20-scene locked test. The original v165 calibration SHA remains `87380590b8d3e5718a8cae87e20ac15108dffb411d5989513d29bf17f09ddd34`. No thresholds tuned from dynamic test results.

## v168: preregistered independent dynamic test

20 fresh scenes across five marker families (clear, oblique, occluded, absent other ID, absent one-bit near-code pattern), each spanning all four original map families. Robot seed = layout seed + 1290. Nominal and extreme range noise are predetermined by map-family index. Data do not establish independent frame-level confidence: frames in a route are correlated, so primary denominator is scene. Fixed optical test protocol SHA `d4758fad76b0222c2b74ad3faaf81eec3fe4f16374e2b58ff97426545cfcd83a`. The 64×64 comparison is the same actual native RGB resized using the original fixed contract, not a separately installed camera.

Additional offline qualification computes whether all four marker corners project in front of the camera and inside the image with a 2 px margin, the front face is visible, the expected projected polygon area is nonzero, and measured segmentation covers ≥80% of that polygon with ≥100 measured pixels. This is stricter than the inherited mask/clear ratio alone; it does not alter runtime reports. Report error conditional on the first report for each target-present scene. Estimated world XY uses level body-camera approximation, known mounting calibration and integrated planar yaw/XY; an exact native-camera transform and true planar pose are separately labeled offline upper bounds, never runtime inputs.

### Results

| Stage | Native normal-origin attempts | Native 2 ms steps | RGB renders | Segmentation renders |
|---|---:|---:|---:|---:|
| v166 matched original/augmented/observer | 12 | 189,390 | 254 | 508 |
| v167 prototype/optical paired | 16 | 256,860 | 1,030 | 2,060 |
| v168 independent corrected optical | 20 | 314,970 | 1,265 | 2,530 |
| Total | 48 | 761,220 | 2,549 | 5,098 |

All 48 numeric receipts valid, no gradient updates. The dynamic camera images are separate from the native dynamics steps. v166 matching: 4/4 triplets exact on recorded traces; v167 8/8 pairs exact on physical/trace receipts. In development, full raw reported 1/6 positive scenes on either camera; full locked improved from 0/6 to 1/6, 64×64 locked stayed 0/6. Both arms 0/2 absent false reports. The single corrected locked development report had 7.71 mm world XY error; it does not establish general localization accuracy.

| Independent test metric | Full raw | Full locked | 64×64 locked |
|---|---:|---:|---:|
| Present scenes reporting | 1/12 | 1/12 | 1/12 |
| Any visible positive scenes reporting | 1/7 | 1/7 | 1/7 |
| Inherited mostly-visible scenes reporting | 1/4 | 1/4 | 1/4 |
| Fully projected / qualified scenes reporting | 1/2 | 1/2 | 1/2 |
| Qualified frames reporting | 6/11 | 6/11 | 1/11 |
| Present-scene frames reporting | 6/765 | 6/765 | 1/765 |
| Absent scenes falsely reporting | 0/8 | 0/8 | 0/8 |
| Absent frames falsely reporting | 0/500 | 0/500 | 0/500 |
| First reported scene relative position error | 2.07 cm | 2.07 cm | 25.44 cm |
| First reported scene estimated world XY error | 2.07 cm | 2.07 cm | 25.56 cm |

Present-scene report Wilson 95% interval 1.49–35.39%; absent scene false-report Wilson upper 32.44%. Correlated frames are descriptive, not independent Bernoulli trials. All three arms report the same scene, layout 16802 (clear marker, stagger map), a physical timeout, **not** a goal-success/rescue trial. Full locked first report is at t=0 with exactly initialized odometry; reporting continues at 0.5, 1.0, 1.5, 2.0, 2.5 s while the robot rotates and moves on the actual simulated trajectory. For those six correlated frames, observed world XY error 0.30–2.83 cm, relative error 0.21–2.42 cm. The 64×64 first report at 0.5 s has 25.56 cm world error and 25.44 cm offline exact-pose error: predominantly an optical estimate failure in this only sample, not demonstrated odometry drift. One scene is not a generalization result.

**Physical goal**: 11/20 reached and 9/20 timed out, no obstacle-contact/fall/out-of-bounds outcomes in these particular runs. Seven of the 12 positive routes reached the physical goal; none of those seven reported the marker. There is no joint target-report + physical-goal success in the positive test scenes. Five positive scenes had no visible marker pixels at any sampled pose; only 2/12 ever had a full, sufficiently unobscured front-face projection; the oblique qualified scene was not detected. The other 10 never met the stricter full projection/visibility rubric. Do not interpret all misses as detector errors or a lack of pixels as a detector failure; equally, do not interpret static v165 as dynamic search completion.

## Judgment and next discriminating experiment

This integrated observer passes noninterference and makes optical coverage failures inspectable. It does not pass a task-level report criterion, and neither view variant nor 64×64 has earned default promotion. The main bottleneck is observation opportunity: preflight exposed a geometry/render bug, and independent full projection coverage is only 2/12. The one moving positive provides an actual reporting trace, not broadly validated localization. The next experiment should distinguish angular FOV restriction from true scene occlusion before changing navigation, e.g. compare a read-only calibrated virtual side-view/pan scan on the same physical trajectory, with matched capture budget where possible. If all views remain occluded, pursue task-aware coverage/waypoint planning or localization only after the physical guards and original goal are preserved. Do not keep retraining the detector or change target placement to get better numbers.

## Reproduction / evidence

```bash
# Optional marker deps plus repository training/simulation runtime deps
python -m pip install -r requirements-training.txt -r requirements-marker.txt
python -m benchmark.fetch_assets --cache .asset_cache
export MUJOCO_GL=egl MESA_SHADER_CACHE_DIR=/tmp/go2_marker_mesa
for split in parity mount_audit development test; do
  python -m training_public.rescue_marker_motion_v166 \
    --cache .asset_cache --split "$split" --out evidence/reproduced_marker_motion --workers 4
done
python -m training_public.rescue_marker_motion_report_v168 \
  --path evidence/reproduced_marker_motion --montage /tmp/marker_motion.png
python -m unittest discover -s tests -p 'test_rescue_marker_motion_v168.py' -v
```

The bundled evidence directory contains actual route receipts, all observed frame hashes and truth/estimated transforms, selected unmodified native RGB and segmentation masks (first, periodic, first detection, first inherited mostly-visible), calibration/lock protocol, full projected visibility and world-error decomposition. Scene family / seed / marker placement are reproducible; no human or private data. The montage selects fixed first scenes by family plus the explicitly labeled sole locked positive report (a physical timeout); archived image timestamps are labeled. The source asset is pinned and retains its original license; no modified mesh or third-party checkpoints are redistributed.
