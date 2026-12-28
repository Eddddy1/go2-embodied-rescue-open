# v190–192 — OOD active verification and image-budget deferral

**Research branch only.** This batch evaluates the v186 optically instrumented
marker mission on explicit new scene factors and a single bounded image-budget
revision. It does not demonstrate physical Go2 operation, real rescue/person
detection, full rubble traversal, a calibrated state estimator, ROS 2/RAP/XR
deployment, or new trained weights. The v183 early blocked-point recovery and
v186 B controller remain untouched.

## v190 — frozen out-of-distribution diagnosis

v186's preceding 0/4 → 4/4 occluded qualification used fresh seeds from the
same geometry generator. To check transfer, six new fixture strata were
declared before evaluation, with two matched seeds per stratum (19000–19011):

| Stratum | New factor |
|---|---|
| Shifted panel | Board shifted laterally; noncolliding panel position, half-width and yaw varied |
| Yawed board | Larger marker yaw (0.52–0.82 rad, opposite directions across the paired stratum) |
| Long range | Board x 2.78–3.03 m, farther than previous fixture |
| Dual panel | Two offset narrow visual occluders rather than a single panel |
| Clear OOD | Shifted/farther marker with no panel |
| Absent OOD | Other ID or a one-bit near-lookalike; varied placement and optional panel |

Each stratum has one nominal range-noise/no-added-odometry-bias case and one
extreme range-noise/synthetic drift case. Drift is a deterministic bias of
±0.0014/±0.0011 m/s in XY and ±0.0018 rad/s yaw, applied **only to the already
estimated odometry**, identically at the runtime and RGB world-pose conversion.
The real simulator root is not passed to either policy. Side and drift/noise
are intentionally balanced but coupled, so this small study cannot isolate
their causal effects or claim a measured real-sensor model. The physical
world, three survey stations, frozen PPO/navigation stack, native 2 ms step,
2 Hz capture cadence, 65 s total cap, 18 RGB maximum, 18 s return cap, visual
gate, distinct-viewpoint and arrival/return rubrics all remain unchanged.
Panels and marker are noncolliding visual geometry, not physical obstacle
or traversability tests.

v183 early recovery and **unaltered v186 B** each ran all 12 new cases from
normal origin:

| Diagnosis: 12 matched pairs | v183 early | frozen v186 B |
|---|---:|---:|
| Strict positive report and return | 1/10 | 5/10 |
| Occluded positive (four OOD occlusion strata) | 0/8 | 4/8 |
| Shifted panel | 0/2 | 1/2 |
| Yawed board | 0/2 | 1/2 |
| Long range | 0/2 | 2/2 |
| Dual panel | 0/2 | 0/2 |
| Clear OOD | 1/2 | 1/2 |
| Strict absent | 2/2 | 2/2 |
| Strict all | 3/12 | 7/12 |
| Verified positive reports (not necessarily returned) | 2/10 | 6/10 |
| Actual return qualification | 10/12 | 10/12 |
| False report on absence | 0/2 | 0/2 |
| Original contact/grid safety failures | 0 | 0 |
| Selected RGB frames | 209 | 201 |
| Conditional reported position error median | 3.271 cm (n=2) | 5.908 cm (n=6) |
| Conditional reported position error P95 | 5.204 cm (n=2) | 7.137 cm (n=6) |

Four strict paired gains, zero strict losses, zero new contact/grid violations.
This confirms some transfer but **not** universal occlusion recovery. Pose
errors are conditional on different reported subsets and must not be compared
as unconditional localization accuracy. Both arms reached actual final
distance just beyond the frozen 0.35 m return threshold on 19007 (dual panel,
~0.3503 m) and 19009 (clear, ~0.3537 m); both were physically near-stopped, not
a fall/contact event. The clear case did produce a verified marker but is not
a strict success without qualified return.

Frozen B remaining failure mechanisms from the actual selected-camera
archives are distinct:

- Shifted 19000 accepted the first valid ID7 pose at capture #18 of 18,
  the last scan tick. No image reserve remained for verification at a new
  viewpoint.
- Yawed 19002 had no board pixels in any selected frame. No target belief
  was established and it could not trigger a causal target-aware waypoint.
- Dual 19006 had visible partial marker and decoded ID7 but the original
  pose gate did not pass. Dual 19007 had partial visible pixels without a
  decoded ID and failed the same return rubric across both policies.
- Clear 19009 verified a marker but the actual return boundary failed.

The separate evaluator-only frame audit preserves all native selected RGB
and segmentation hashes, raw IDs/pose metrics and static panel-hidden camera
reconstruction receipts; these diagnostics never become runtime target
inputs. A static render worker stalled on the first attempt after asset
verification and was interrupted without any archived static receipt;
a fresh spawned-process run with single-thread OpenCV produced the actual
counted diagnostic evidence. No native physical rollout was repeated by this
diagnostic. The reconstructed camera has the exact archived base root pose
and calibrated mount, default robot joints, so it is not full-state dynamics
replay. The successful completed audit rechecked all 201 frozen selected RGB/mask receipts and rendered 180 new static RGB plus 180 segmentation images at 30 saved roots; selected reconstruction mask IoU ≥0.99466. For yawed 19002, hiding the panel restored both sampled P1 opportunities, whereas P2/P3 remained zero-pixel in all three cameras even after panel removal. For both dual-panel cases, P1 became gate-visible with panel hidden, but P3 actual and panel-hidden maximum pixel counts were identical (485/503), and did not pass the gate. In 19006 the decoded pose specifically failed the 12 px minimum-side gate; in 19007 no unique target pose was decoded. These are exposure/scale/decoder failures, not all direct panel occlusion.

[Locked OOD diagnosis](../evidence/rescue_ood_v190/lock.json) ·
[Result/paired receipts](../evidence/rescue_ood_v190/diagnosis_summary.json) ·
[RGB and static failure audit](../evidence/rescue_ood_audit_v190/summary.json)

## v191 — one bounded pre-holdout revision

The late first valid report in 19000 motivates **reserve image budget, not
more Agent complexity**. At an earlier original survey station, if the first
three camera views yield **no accepted target report anywhere** in the
mission, the candidate defers that station's second rendering cycle. It
retains the original scan-state dwell, update of measured range/grid memory,
zero translation and navigation clock; it does not skip the station or
accelerate physical movement. Existing repeat observations are retained
whenever any accepted target evidence already exists. If first current-station
evidence arrives on the final scan-expiry tick, and at least three images
are reserved, one handoff allows the unchanged B active-decision hook to
evaluate immediately instead of transitioning to return first. This does not
add extra time or motion budget, admit an unqualified report or weaken
return/arrival constraints. B's all-estimated-stations-arrived admission,
one-extra-waypoint limit, LiDAR/known-free grid guard, target uncertainty
margin, closest-camera alignment and distinct physical viewpoints remain.
The additional RGB-derived normal estimate in the candidate observer is
logged as auxiliary metadata only; the budget decision and active-point score
do not consume it.

The candidate was locked before new held-out testing; all twelve v190 cases
were rerun **candidate only**, and the previously measured frozen B rows
were reused as the development comparator, not counted again.

| Development (12 diagnosis cases) | v186 B | Budget revision |
|---|---:|---:|
| Strict positive | 5/10 | 5/10 |
| Strict absent | 2/2 | 2/2 |
| Verified reports | 6/10 | 6/10 |
| Actual returns | 10/12 | 10/12 |
| Original contact/grid safety failures | 0 | 0 |
| Selected RGB frames | 201 | 144 |
| Native steps | 226,900 (v190 reuse only) | 228,850 (new) |

No strict outcome gain or loss. Image count dropped by 57 (28.4%). All 60
deferred observations have exact archived comparator root records
(position, quaternion, velocity and simulation tick) and matching camera
indices. Only one comparator image had any board pixels (a non-target ID in
an absent case); **none** passed the unchanged target gate. This is
evaluator-only matched evidence, not a guarantee that future scenes will never
lose an accepted repeat.

The late 19000 case obtained a real extra observation opportunity after
reserving six images and physically reached P4. It used 15 instead of 18
images, but the three actual extra images had 963–978 board pixels and none
decoded ID7; the mission returned without a strict report. Resource
availability was repaired, not the actual geometric/decoder limitation.
No second development revision was made. The gate was not weakened, and no
candidate parameter was changed after new held-out testing started.

[Pre-holdout lock](../evidence/rescue_budget_v192/lock.json) ·
[Development paired summary](../evidence/rescue_budget_v192/development_summary.json)

## v192 — frozen independent OOD and fresh nominal retention

After development, unchanged frozen B and the budget candidate each ran the
12 fresh OOD seeds 19200–19211. Four fresh original-generator seeds
19280–19283 (one per original kind, nominal original noise only) formed a
separate limited retention cohort. Neither group had been run during
development; all 32 physical attempts are new, with no baseline replay.

| Independent OOD (12 matched pairs) | Frozen B | Budget revision |
|---|---:|---:|
| Strict positive report and return | 5/10 | 5/10 |
| Shifted panel | 0/2 | 0/2 |
| Yawed board | 1/2 | 1/2 |
| Long range | 2/2 | 2/2 |
| Dual panel | 0/2 | 0/2 |
| Clear OOD | 2/2 | 2/2 |
| Strict absent | 2/2 | 2/2 |
| Overall strict rubric | 7/12 | 7/12 |
| Actual return | 12/12 | 12/12 |
| False reports on absence | 0/2 | 0/2 |
| Original contact/grid safety failures | 0 | 0 |
| Conditional reported position error median | 3.933 cm (n=5) | 3.933 cm (n=5) |
| Conditional reported position error P95 | 10.804 cm (n=5) | 10.804 cm (n=5) |
| Selected RGB frames | 202 | 142 (−29.70%) |
| Native 2 ms steps | 230,550 | 230,550 |

| Fresh original-generator retention (4 matched pairs) | Frozen B | Budget revision |
|---|---:|---:|
| Strict positive report and return | 2/3 | 2/3 |
| Clear / blocked / occluded strict | 1/1 / 0/1 / 1/1 | 1/1 / 0/1 / 1/1 |
| Strict absent | 1/1 | 1/1 |
| Overall strict rubric | 3/4 | 3/4 |
| Actual return | 3/4 | 3/4 |
| False reports on absence | 0/1 | 0/1 |
| Original contact/grid safety failures | 0 | 0 |
| Conditional reported position error median | 1.190 cm (n=2) | 1.190 cm (n=2) |
| Selected RGB frames | 55 | 43 (−21.82%) |
| Native 2 ms steps | 74,700 | 74,700 |

Across all 16 independent pairs there were **zero strict gains and zero
strict losses, zero report/return changes and zero new original
contact/grid safety events**. Every pair had **identical command, range,
pose and dynamics trace hashes**, elapsed duration, and reported world XY
(if present). The same nominal blocked failure at 19281 exhausted return
qualification in both arms (actual final distance 0.360 m and speed
0.170 m/s). No new independent case triggered the final scan-expiry handoff,
so the development 19000 opportunity mechanism remains unqualified for
actual independent success.

The aggregate independent selected RGB count dropped from 257 to 185
(−72, **−28.02%**), while physical step count was unchanged. All 72 omitted
candidate frames matched a frozen comparator image at the **exact archived
root record** and camera. Two had visible marker-board pixels and none passed
the frozen target gate. These are measured evaluator-only omissions, not a
runtime visibility assumption or proof that a valid future observation
cannot be lost. We do not claim speedup: the physical dwell was deliberately
preserved, and no timing reduction or independent success gain occurred.

The independent OOD success level (5/10 positives, 3/8 occluded strata)
continues to expose substantial geometry/decode bottlenecks. In particular,
both shifted-panel and both dual-panel test seeds failed despite unchanged
motion and image-budget efficiency. The small original-generator retention
cohort is only nominal range-noise qualification, not a comprehensive
non-regression claim.

[Independent summary](../evidence/rescue_budget_v192/test_summary.json) ·
[Exact omitted-frame audit](../evidence/rescue_budget_v192/omission_audit.json)

![Independent retained success, actual path and archived accepted views (seed 19203)](../assets/rescue_budget_v192_paths.png)

The illustration uses the first independent retained strict success with
fewer frames (19203, 16 → 10), not a new success or selected best error.
Marker/panel overlays are evaluator-only. Actual camera observations are
from the existing simulation archive.

## Accounting, reproducibility, next decision

| Stage | New native runs | New native 2 ms steps | Actual selected dynamic RGB / segmentation |
|---|---:|---:|---:|
| v190 frozen diagnosis | 24 | 452,850 | 410 / 410 |
| v190 static audit | 0 | 0 | 0 / 0 (180 + 180 new static renders separately) |
| v191 candidate development | 12 | 228,850 | 144 / 144 |
| v192 fresh independent OOD and retention | 32 | 610,500 | 442 / 442 |
| **Total** | **68** | **1,292,200** | **996 / 996** |

All 68 native physical runs were numerically valid without warnings. The
earlier worker-aborted static attempt has no archived render receipts and
is excluded from counted static renders; no physical attempt was interrupted.
No gradient steps, policy weights or real robot trials were added. All
selected RGBs, board masks, root and control traces, estimated odometry
bias receipts, candidate decisions, physical arrival/evaluation receipts,
static evidence and locked configuration hashes are shipped for audit.

Reproduce with the existing pinned benchmark assets/environment
(MuJoCo 3.3.7, OpenCV 4.13, original ONNX policy and EGL-supported renderer):

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
python -m training_public.rescue_mission_ood_v190 --cache .asset_cache --out evidence/rescue_ood_v190 --workers 3
python -m training_public.rescue_ood_audit_v190 --cache .asset_cache --data evidence/rescue_ood_v190 --out evidence/rescue_ood_audit_v190 --workers 2
python -m training_public.rescue_mission_budget_v192 --cache .asset_cache --out evidence/rescue_budget_v192 --reference evidence/rescue_ood_v190 --split development --workers 3
python -m training_public.rescue_mission_budget_v192 --cache .asset_cache --out evidence/rescue_budget_v192 --reference evidence/rescue_ood_v190 --split test --workers 3
python -m training_public.rescue_budget_report_v192 --evidence evidence --plot assets/rescue_budget_v192_paths.png
python -m unittest discover -s tests -p 'test_rescue_budget_v192.py' -v
```

Use separate output paths for further experimentation, not overwriting the
frozen research artifacts. Static rendering pixel hashes can vary with
graphics implementation.

**Do not promote a default success-improvement claim.** The single budget
revision measurably lowers camera selection workload in these controlled
fixtures without changing physical outcomes, but solving visual target
discovery, pose gate qualification and localization/return accuracy now has
higher value than further tuning this budget rule. In the no-first-evidence
cases, an independently validated viewpoint-discovery policy (observation
geometry and uncertainty, not hidden scene truth) is a more useful next
study. In partial/oblique visible cases, separate image scale/incidence and
pose quality from valid target identity; use raw RGB for hypothesis generation
but maintain independently frozen evidence/negative/physical-return gates
for verification. The observed return-boundary misses motivate a separate
state-estimator stress experiment. Do not interpret these flat simulated
marker fixtures as complete rubble rescue.
