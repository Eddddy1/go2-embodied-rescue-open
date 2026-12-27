# v163–165 · Native virtual RGB rescue-marker benchmark

This is a new task-level **instrumented rescue beacon proxy**, not
a human/victim detector, semantic search in real ruins, real sensor
validation, local or whole-route locomotion success, or a replacement for
the default controller. In particular, the previously qualified 5cm and
failed 9cm isolated locomotion findings are unchanged. No robot trajectory
or physics integration is run in this study.

## v163: actual rendered visual observations

A 24cm procedural 4×4_50 ArUco marker (#7, with its standard black
border and a white quiet zone) is constructed from discrete native MuJoCo
tile geometry, not an image pasted into the camera output. Marker #23 is a
separate distractor. Negative scenes include a different dictionary ID
or random binary patterns with no target. Occluded scenes keep the actual
target but place a native panel in front; one scene has no visible target
pixels in any observation. The virtual camera uses 320×240, vertical FOV
60°, nominal position x=.22m, z=.40m with static small view changes,
matching the project's provisional optical intrinsics and approximate
mount height, **not a robot-mounted hardware calibration**. Geometric
clutter, view angle, distance and dim lighting vary with independent
scene seeds. No person geometry or person identity is used.

Each scene has three independently rendered static viewpoint snapshots,
not a timed video or actual walking sequence. Native segmentation is
rendered once with the actual panel and once with only that panel hidden
for evaluation. It labels the actual target tile visible pixel count
and fraction of clear projected pixels; it is never used by detection.
Mostly visible is preregistered as ≥100 visible pixels and ≥0.8 visible
fraction. All target-present scenes remain in the recall denominator,
regardless of visibility. Camera pose, scene geoms and projected mask
are evaluator-only.

| Group | Independent scene groups | RGB renders | Native segmentation renders |
|---|---:|---:|---:|
| Development (seeds 16300–16351, six families) | 12 | 36 | 72 |
| Calibration (16400–16453) | 24 | 72 | 144 |
| Locked test (16500–16557) | 48 | 144 | 288 |
| Extra held-out negative stress (16580–16587, one-bit-near code) | 8 | 24 | 48 |
| Total main benchmark | **92** | **276** | **552** |

The extra negative stress scenes deliberately contain a near-code
lookalike, not a damaged target beacon. Declared before independent test
was rendered, with a gate frozen from calibration. Neither stress nor test
changes the rule. Development-only preliminary render checks (19 RGB and
37 segmentation calls including one simple prototype and six development
examples) and the independent 3 RGB +6 mask native render smoke replay
are excluded from independent counts. No dynamics steps or learning
updates. Shards contain actual native RGB, visible and clear segmentation
masks and explicit scene/frame seed receipts with SHA-256. Raw evaluation
mask arrays are included for transparency, but the RGB-only inference API
does not accept them or import the simulator.

## v164: calibrated RGB-only detector

OpenCV ArUco detection with subpixel corner refinement, known marker
size and virtual camera intrinsics. Unique expected ID and positive
IPPE-square pose candidates only, lowest observed reprojection RMS,
not nearest evaluator truth. No scene, segmentation or true pose enters
inference. OpenCV's perspective camera coordinates are +x right, +y
down, +z forward; true camera-relative pose is computed independently
from the native camera rotation/position and actual front marker face.
The marker side is fixed in both arms.

Compare native 320×240 against the existing **64×64 full-frame bilinear
resize** using scaled calibrated intrinsics, not a crop or superresolution.
Full-resolution use is a different, explicitly labelled virtual
observation contract; it cannot be treated as the existing 64×64
deployment interface. Translation and bearing/range estimates are
conditional on successful reporting (misses are separate).

The 16 positive and eight negative calibration groups select a quality
gate from 25 fixed combinations per resolution: zero absent-scene false
reports, at least three reported positive scenes, P95 position error
≤0.20m, P95 bearing error ≤5deg, then maximize scene report recall,
mostly-visible recall and minimize P95 position error. This is a small
empirical screening rule, not a safety guarantee. Frozen SHA256
`87380590b8d3e5718a8cae87e20ac15108dffb411d5989513d29bf17f09ddd34`:
full minimum side 0 px (no additional floor), reprojection RMS ≤0.25 px,
border margin ≥2 px; 64×64 ≤0.5 px RMS and ≥2 px border margin.
Both pass calibration (full 25/25 eligible, 64×64 15/25), but the
64×64 positive report coverage is low (3/16 vs 12/16 at full size).
Also compare an explanatory **two-of-three** static-view confirmation
using the same locked rule. No tracking, fusion, elapsed real time or
robot motion is claimed; report the second accepted frame only.

## v165: independent results

| Virtual optical input / reporting rule | Target-present scene reports /32 | Mostly-visible scene reports /24 | Absent false reports /16 | Position P95 among reported | Bearing P95 |
|---|---:|---:|---:|---:|---:|
| 320×240 raw unique-ID pose | 24 | 24 | 0 | .0553m | .139° |
| 320×240 calibrated single | 24 | 24 | 0 | **.0502m** | **.121°** |
| 320×240 calibrated two-of-three | 19 | 19 | 0 | .0513m | .117° |
| 64×64 raw | 7 | 7 | 0 | .1047m | .763° |
| 64×64 calibrated single | 7 | 7 | 0 | .1047m | .763° |
| 64×64 calibrated two-of-three | 7 | 7 | 0 | .1224m | .657° |

Full-resolution selected single has 24/32=75% scene recall (Wilson 95%
.579–.867); mostly visible 24/24 (Wilson .862–1.0), near/far/oblique
each 8/8; **occluded 0/8**, one fully hidden, seven partly visible.
64×64 selected single 7/32=21.9% (Wilson .110–.388), near 7/8,
far/oblique/occluded 0/8 each. Seventeen matched scene gains, zero losses,
with the same native rendered images. Full raw has 71/72 mostly-visible
frame reports; calibration accepts 56/72. Its scene count remains equal
because each clear scene has multiple views, but single-frame coverage
decreases. Requiring two successful observations loses five positive
scene reports without reducing the observed zero false alert count.
Neither thresholding nor the two-view rule is claimed to improve all
metrics over raw detection.

Absent-target heldout test: 0/16 scene false reports (48 frames).
Near-code extra stress: 0/8 scene false reports (24 frames) under all
arms. Pooled descriptive bound for these two negative cohorts 0/24,
Wilson 95% upper **13.8%**; report by cohort separately and do not treat
correlated within-scene frames as independent or imply zero real-world
false alarm rate. In the dim subset, full single reports 6/8
target-present scenes vs 1/8 for 64×64. No training changes or
hardware claims.

For the full-resolution calibrated single's 24 reported scenes,
camera-relative Euclidean position error median 0.0092m, P95 0.0502m,
max 0.0689m; range P95 0.0502m and bearing P95 0.1206deg. These
conditional pose metrics do not hide the missed target scenes.

**Decision:** retain as a research task-level observer and evidence stack.
Current 64×64 contract is severely resolution-limited for this marker size;
full native virtual RGB is a meaningful conditional improvement, not
permission to alter a real hardware contract. No claim to detect an
unmarked person. Next compare raw vs locked single-frame reports on
the *same actual* native safe flat-navigation trajectories, with marker
objects excluded from collision and navigation ray groups; no controller
changes, true pose/visibility solely for evaluation. Report whether a
marker is actually observed along motion and how estimated odometry
affects world-location output. Keep physical goal success separate from
marker reports. An instrumented beacon is not complete rescue autonomy.

## Reproduction and scope

Separate optional `requirements-marker.txt` (OpenCV 4.13.0.90, NumPy
2.3.5, MuJoCo 3.3.7, Pillow 13.0.0). No changes to navigation imports or
core requirements. Project-owned procedural scenes, numeric receipts and
native observations under repository license. OpenCV is a third-party
Apache-2.0 dependency installed independently; its library binaries
are not redistributed here. Standard dictionary used through API, no
external textures or real persons. Sources:
[Garrido-Jurado et al., Pattern Recognition 2014](https://doi.org/10.1016/j.patcog.2014.01.005),
[OpenCV 4.13 ArUco detection](https://docs.opencv.org/4.13.0/d5/dae/tutorial_aruco_detection.html).
We apply the standard library, not reproduce the paper's experiments
or propose a new fiducial dictionary.

```bash
python -m pip install -r requirements-marker.txt
export MUJOCO_GL=egl
for s in development calibration test negative_stress; do
  python -m training_public.rescue_marker_v163 --split "$s" --out evidence/rescue_marker_v165
  python -m training_public.rescue_marker_detector_v164 --split "$s" --path evidence/rescue_marker_v165
done
python -m training_public.rescue_marker_report_v165 --path evidence/rescue_marker_v165 --montage assets/rescue_marker_v165_examples.png
GO2_MARKER_NATIVE_RENDER=1 python -m unittest discover -s tests -p 'test_rescue_marker_v165.py'
```
The calibration pass must precede test. On different GPU drivers raw
render bytes may differ; archive SHA validates the published observations,
while independent render smoke validates geometric visibility and
detector/pose criteria instead of claiming cross-device bit identity.
[Actual native example montage](../assets/rescue_marker_v165_examples.png)
uses the first fixed seed per family, including occluded and negative
cases (no hand-selection by success). Full data and metrics are in
`evidence/rescue_marker_v165/`.
