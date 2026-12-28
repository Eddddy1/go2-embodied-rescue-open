# v181–183 — persistent rescue-task harness and physical closed-loop verification

**Scope:** simulation-only research prototype inspired by
[XR-Harness](https://arxiv.org/abs/2612.26417) and its
[open implementation](https://github.com/X-Square-Robot/xr-harness).
Not a reproduction, ROS 2 deployment, RAP integration, trained VLM/VLA,
human/victim detector, hardware rescue, or a complete original rubble course.

Parent public experiment: `dabd4a3e772c81f58010a13db588c7fd817ab4eb`.
The original public navigation and physics code, weights, camera gate,
range censor and collision criteria remain unchanged. This new task-layer
benchmark uses a separate native session implementation. An experiment branch
is not the default system.

## 1. Actual work and evidence accounting

| Stage | Physical tasks executed | Native integration steps (2 ms) |
|---|---:|---:|
| v181 original vs persistent 6 s parity, four paired layouts | 8 | 24,000 |
| v182 fixed sequence vs early observed-block recovery, eight paired development scenes | 16 | 309,350 |
| v182A causal active viewpoint, eight additional development runs | 8 | 162,200 |
| v182B corrected active alignment, eight additional development runs | 8 | 158,250 |
| v183 frozen fixed vs early recovery, sixteen independent pairs | 32 | 620,050 |
| **Total** | **72** | **1,273,850** |

All 72 numerically valid. Mission executions 64; parity executions 8.
960 selected native RGB and 960 native segmentation renders across the
mission executions, not separate physics updates or independent scenes.
Zero training gradients or original rubble-course trials. Development
candidate executions are not counted again when reusing fixed baseline
data in a summary. No new motion or perception model weights.

## 2. Architecture: one continuous episode, not repeated reset

The experimental stack separates the following interfaces:

| Layer | Implemented contract | Inputs and checks |
|---|---|---|
| Native runtime (v181) | `NativeSession.advance` | One persistent MjData, one normal reset, same frozen PPO feature/PD equations, 2 ms MuJoCo step, 20 ms policy step, 100 ms navigation tick, real range and integrated odometry; terminal actual contact/fall/bounds/numeric checks |
| Navigation skill | existing `CensorTracker` | Estimated pose, noisy 72-ray range, a task waypoint; original sampled .55 m inflated-grid / .48 m live forward guard, same policy/range/control settings |
| Observation skill | `OpticalObserver` | Actual selected 320×240 RGB, v174 **exact locked** unique-marker gate, fixed optical calibration, estimated odometry; never receives truth as a decision input |
| Task controller (v182) | `Mission.control` | Deterministic finite-state task: NAVIGATE → SCAN → next station / verify → RETURN → SETTLE; emits typed event receipts and switches the goal-specific path without resetting the plant, policy history, time, RNG or fused map |
| Verification | `verified_pair` | Two accepted target-ID reports from distinct stations and distinct RGB receipts, at least .25 m estimated viewpoint displacement, world XY consistency ≤.20 m; evaluator independently requires actual station reach and actual viewpoint separation |
| Recovery | observed blocked-goal streak | If the current goal is blocked in the observed inflated map and no path for eight consecutive navigation ticks, early-recovery arm abandons that station and continues to the next surveyed point |

Runtime never receives target ground-truth position, simulator true root
pose, evaluator visibility masks or true obstacle boxes. Map and camera
receipts retain those separately for evaluation. The sensor model, known
initial pose and virtual camera assumptions remain, so this is not a
claim of hardware localization. The existing low-level controller is
not replaced by an LLM.

### v181 parity

For fresh layout seeds 18100–18103, both old `nav_v01.rollout` and the
persistent runtime used the same frozen CensorTracker, exact original
physical start, RNG, 6 s clock, goal, policy and same nominal range noise.
All four pairs had byte-identical hashes for **actual qpos/qvel/control,
range, pose, and high-level commands**, same terminal status and
3,000 native steps per execution. The separate runtime therefore
matches the original benchmark on these four finite prefixes.
This does not prove arbitrary future parity on all terrain.

During task execution transitions record actual native time, evaluator XY,
velocity and full integration-state hash. Archived root arrays preserve
the 20 ms clock, and one reset is recorded per execution. No movement
between stations is simulated by teleporting or replacing a successful
segment with a static pose.

## 3. v182: real observations, recovery and controlled failures

Mission manifest contains three survey stations P1/P2/P3 and safe
return at origin. Four independently seeded scenario families:
clear view, P1 physically blocked by an obstacle, visual occluder
(noncollision physical render object, invisible to navigation rays),
and absent target (other-ID or altered-code non-target board).
Both modes receive the same station manifest; marker positions jitter
independently of actual trajectories. Nominal and extreme original range
noise/dropout alternate across matched scene groups. Both arms get 65 s
maximum episode time, 12 s station deadline, up to 3 s stationary scan
at each station, 2 Hz selected RGB, at most 18 RGB captures, and 18 s
return deadline. No true pose, future frame or geometry-fed viewpoint
selection. This task time budget is *not* the old 38 s single-goal
benchmark and cannot be compared to it.

Fixed sequence is a strong baseline: it also uses three stations and
the same verification, and moves on after a station timeout. The adaptive
arm changes only early abandonment of an observed blocked waypoint;
all scan, verification, return and terminal rules stay frozen.

Development seeds 18200–18207: six positive, two negative. Fixed correct
report + actual safe return 4/6, adaptive 3/6; both strict negatives
2/2. Early recovery worked in both blocked scenes but lost one old
success (18205 extreme noise: first evidence accepted, second rejected,
return timed out). There were no newly observed collision/fall/out-of-bounds
events. Therefore development did **not** qualify a default promotion.
Independent test had been locked beforehand and was retained to measure
generalization of this fixed design, not to select on test.

### Rejected active-verification candidates

We examined actual RGB and board-pixel receipts on development runs:
occluded scenes achieved the last station but only that station reported
the target. Repeated frames at the same station cannot count as independent
confirmation. In 18205 the second station's real ID7 frame could be rejected
by the original calibration; decreasing the threshold would not address
the unverified return.

- **v182A:** when final planned station had no verified pair, consult an
  accepted prior report, choose a 0.65 m lateral/away viewpoint from observed
  known-free cells with actual range/turn guards. Same time/18-image cap.
  Six positive runs selected an extra site but **0/6** correctly verified,
  versus 3/6 early recovery. Actual camera receipts at the new stations
  showed zero board pixels. It prematurely left the final station before
  its own scan completed and traveled in a direction that turned the camera
  away. This candidate is rejected; no held-out run was performed.
- **v182B:** preserve current station's full three-view cycle and require
  current-station accepted evidence before extra viewpoint; explicitly
  align at the selected station with the observed .60 m finite-hit turn
  check, yaw ≤.8 rad/s, no translation during alignment, 8 s deadline,
  same 18 image cap. The two occluded development cases actually took
  the extra waypoint and 42/47 guarded yaw ticks. Actual board visibility
  partly recovered, but neither yielded an accepted second station report.
  All old early-recovery positives retained; still 3/6 correctly reported,
  2/2 absent, no net task benefit. **Not admitted to independent test.**
  Do not tune it again simply to force a positive result.

These are causal, physically executed development attempts, not invented
or replay-only outcomes. Original negative candidate archives and both
source/config locks are retained. Formal continuous swept-body clearance,
full-coverage sensing and real camera mount are not proven by these
sampled controls.

## 4. v183 independent test (16 matched scenarios)

Frozen seeds 18300–18315: 4 clear, 4 blocked, 4 occluded, 4 absent.
Each arm uses one normal reset per episode, fresh 72-ray noise/dropout
with paired seed, physical native RGB and same total/observation budget.
A positive report scores only if correct ID and two actual reached distinct
stations with actual separation ≥.25 m and world error ≤.20 m. Strict
positive further requires actual return within .35 m and speed ≤.10 m/s,
plus unchanged safety/numeric guards. Strict negative requires no report,
actual visit to all three stations and actual safe return; this is an
operational survey result, not a proof that no target exists.

| Metric | Fixed | Early recovery |
|---|---:|---:|
| Correct independently verified marker + actual safe return (positive) | 6/12 | **7/12** |
| Clear present | 4/4 | 4/4 |
| Blocked P1 present | 2/4 | **3/4** |
| Occluded present | 0/4 | 0/4 |
| Strict absent survey + return | 4/4 | 4/4 |
| Strict all-scene outcome | 10/16 | **11/16** |
| Actual safe return (all scenes) | 16/16 | 16/16 |
| False target report (absent scenes) | 0/4 | 0/4 |
| Physical unsafe / numeric invalid / forward-guard violation | 0 / 0 / 0 | 0 / 0 / 0 |
| Actual RGB / segmentation renders | 231 / 231 | 232 / 232 |
| Conditional reported XY P95 | 2.06 cm (n=6) | 2.35 cm (n=7) |

All four blocked scenes triggered observed-map recovery; no target
was inferred from the injected barrier. One additional positive goal,
18309; zero old strict goals lost in independent test. Median blocked
elapsed-time reduction **11.25 s** (individual 11.3, 10.8, 11.8, 11.2 s).
For example 18309 fixed returns without verified marker at 50.5 s;
early recovery reports from P2/P3 and actually returns at 38.7 s.
Two distinct RGB views at 13.5 s and 20.5 s; report error 1.83 cm.
The visualization uses actual archived root positions and native RGB,
not a generated scene or extra rollout. Both strategies still fail
all four occluded cases: visibility and physically distinct observation
opportunity remain limiting. Negative scenes are few (zero reports out
of four is compatible with a substantial error probability); no
hardware false-alarm or risk guarantee. Conditional error increases
slightly; it is not accuracy on all target-present scenes. The fixed
and adaptive visual budgets are capped equally, actual total images
231 vs 232 rather than exactly equal.

![Actual blocked-layout paths and two native RGB receipts](../assets/rescue_mission_v183_paths.png)

**Decision:** concrete limited task-level closed-loop proof with real
blocked-route recovery and measurable time saving. Independent one-scene
gain is promising but development lost one old success, so keep as an
experimental candidate, not a changed default or a claim of robust
closed-loop rescue. Active-view variants did not pass development
admission. The original rubble-course and physical terrain bottleneck
remain separate.

## 5. Reproduce and integration boundary

From repository root, after installing pinned training and optional
marker requirements, fetch the licensed model and policy:
```bash
python -m benchmark.fetch_assets
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
python -m training_public.rescue_mission_v183 --cache .asset_cache --out evidence/rescue_mission_v183 --split parity
python -m training_public.rescue_mission_v183 --cache .asset_cache --out evidence/rescue_mission_v183 --split development
python -m training_public.rescue_mission_active_v183 --cache .asset_cache --reference evidence/rescue_mission_v183 --out evidence/rescue_mission_active_v183 --split development
python -m training_public.rescue_mission_align_v183 --cache .asset_cache --reference evidence/rescue_mission_v183 --out evidence/rescue_mission_align_v183 --split development
python -m training_public.rescue_mission_v183 --cache .asset_cache --out evidence/rescue_mission_v183 --split test
python -m training_public.rescue_mission_report_v183 --evidence evidence --plot assets/rescue_mission_v183_paths.png
python -m unittest discover -s tests -p 'test_rescue_*v183.py' -v
```
Published protocol lock SHA (v181–v183 primary):
`2fec91211e70f76fcb2ee5cef21a7e1ed215c172c550f52ba3a4552f9e80fbd7`.
Active variant locks live in their respective evidence directories.
All selected native RGB and individual board masks, 20 ms actual roots,
100 ms estimated commands, scene-separated metadata, actual guard receipts,
reports and evaluator state transitions are archived. Tests recompute
source locks, frame hashes, OpenCV detections, multi-view confirmation,
time/pose consistency, aggregate results and the extra viewpoint guard.

The intended next transport is a small ROS 2 action or RAP adapter
**only after validating an actual Go2 interface**: discover the available
navigation/observation/stop capabilities, accept stamped mission goals,
stream state/skill completion and cancellation, expose bounded error
codes and keep the low-level motion safety independently enforced.
This branch supplies a transport-neutral native task runtime; it neither
installs XR Harness, runs ROS 2 nor claims a Go2 RAP adapter. The next
research step is sensor-informed better viewpoint selection (including
heading at arrival, occlusion probability and pose uncertainty) with
fresh frozen cohorts and comparisons at matched observation/physical
budgets. Do not conflate task-level recovery with the unsolved 9 cm
contact-dynamics mechanism.
