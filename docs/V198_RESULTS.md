# v196–198 — guarded discovery of initially unseen and partially visible markers

**Research-only native MuJoCo simulation.** The civilian task is a virtual
instrumented rescue-marker survey, independent two-view confirmation and
qualified return, not a real-world person detector, complete rubble rescue,
ROS/RAP deployment, or real Go2 validation. No weights or gradients added.

## v196 — isolate optical coverage, panel occlusion and pose gate

Rechecked the actual RGB and board masks of the 12 earlier v192 independent
OOD **budget candidate** rows, now used as historical diagnosis, not a new
holdout. The five failed positive missions illustrate three different
mechanisms. In each failed row, select the last authentic camera observation
at each visited station (no selection by oracle result); reconstruct the
exact saved base root, original calibrated camera mount and default joints.
Evaluate eight sampled horizontal yaw orientations from −135° through 180°
with the real visual panel and the panel hidden, plus an original-camera
mask consistency receipt. This is static camera reconstruction, not measured
robot turning or exact full-state replay; no oracle image, mask or target
geometry is passed to runtime.

- 19202 yawed board: no initial accepted pose; at original P2 selected
  image had zero board pixels, but a reconstructed actual-panel alternative
  yaw passed the gate. At P3 none of the sampled actual/hidden yaw views
  passed. This supports active angular coverage, not weakening the detector.
- 19200 and 19201 shifted panel: accepted P3, then failed at P4 despite
  decoded ID7 and thousands of visible pixels. Selected pose reprojection
  RMS exceeded the frozen 1 px gate (19200 1.071/1.135; 19201
  1.489/1.321/1.117 px). At 19200 one alternate actual-panel yaw passed;
  19201 no sampled yaw passed even with the panel hidden.
- 19206 and 19207 dual panel: accepted P3, then P4 contained thousands of
  visible pixels but did not decode ID7; hidden-panel alternate yaw passed
  when all actual-panel alternatives failed. This is a distinct partial
  occlusion/decode issue.

The historical archive recheck contains 142 selected actual RGB/mask pairs.
There are five reconstructed failed cases at 19 saved roots (323 new static
RGB and 323 segmentation; zero dynamics). Original-camera mask IoU is
reported in the actual audit summary. A cloud reset erased the initial
temporary audit; this deterministic reconstruction was rerun from the
immutable existing public archives. No original physical run is newly
counted by the reconstruction.

[Diagnostic summary](../evidence/rescue_discovery_audit_v196/summary.json)

## v197 — one pretest bounded candidate

Comparator: the v192 image-budget deferral candidate, not the weaker v183
early-recovery or v186 fixed-budget controller. All original mission
stations, frozen ONNX gait, LiDAR observed-map and forward guards, 65 s
total/18 image cap, 2 Hz camera cadence, 18 s return cap, original visual
PnP evidence gate, distinct actual viewpoint and position-consistency
requirements remain unchanged. The original three station arrivals, no
verified report and qualified return remain necessary for strict absent
cases; additional exploration does not itself satisfy absence.

The new candidate preserves original verified success behavior and adds
three bounded conditional behaviors:

1. **Initial angular coverage:** at the middle planned station after the first
   three camera views, only if no accepted target evidence exists and time/
   image reserve and finite measured turn clearance permit, turn toward the
   uncovered sector in the direction of the next known survey leg. At most
   one additional side-camera observation. No fixture class or target
   ground truth used. The turn is physically executed with the original gait
   and rechecked measured clearance; no teleporting/pan-camera oracle.
2. **Discovery:** if the planned survey completes without accepted target,
   one additional observed-known-free waypoint may be chosen if reserve
   allows. Use a weak unique decoded ID7 pose with bounded size, reprojection
   and position uncertainty as a *navigation-only* proposal, otherwise rank
   new candidate poses by distance from past observed camera positions,
   travel turn and return distance. Weak image evidence never enters accepted
   reports; no report without the unchanged strict gate.
3. **Partial observation recovery:** if the original verification attempt
   exhausted or discovery obtained only one accepted report, one more
   physically distinct waypoint may be chosen. Score candidate rays by
   angular novelty from the failed view, similarity to the previous
   accepted ray, standoff, clearance and an optional accepted RGB PnP plane
   normal (only with sufficient horizontal component and residual
   separation). The score is a heuristic, not a calibrated visibility or
   return guarantee. No hidden panel/target/mask is used. At most two extra
   waypoints in total, same time and image caps. A correct confirmed
   report still requires two actual distinct station arrivals and accepted
   RGB poses with bounded world consistency.

All historical OOD seeds 19200–19211 are the development set, with the already
measured v192 budget-candidate rows reused only as development baselines.
The new candidate executes them from normal origin. A separate lock
precedes the fresh evaluation seeds and includes source hashes and archived
diagnostic receipts. No tuning from the held-out outcome.

| Historical development (12 cases) | v192 budget | New candidate |
|---|---:|---:|
| Strict positive report and return | 5/10 | 6/10 |
| Correct reported marker (may fail return) | 5/10 | 7/10 |
| Strict absent | 2/2 | 2/2 |
| Overall strict | 7/12 | 8/12 |
| Actual return | 12/12 | 11/12 |
| New original contact/grid safety events | 0 | 0 |
| Selected dynamic RGB | 142 | 155 |
| Native 2 ms steps | 230,550 (previously measured, reused) | 239,450 (new) |

One strict paired gain and no strict loss, **one return regression**. In
19200 the sweep image was not accepted; later actual P3 and P4 observations
both passed the gate and returned (world error 0.964 cm; previous P4 RMS gate
failed). Since the sweep changes the physical heading, elapsed clock and
later trajectory, this is a system-level improvement and not isolated
causal proof that camera yaw alone fixes PnP. In 19201 the middle-station
sweep obtained an accepted P2 view and the subsequent P3 image verified it,
but actual terminal distance 0.3582 m exceeded the unchanged 0.35 m threshold,
so it is report-only and **not** a strict gain. In 19202 the sweep was
abandoned before capture, an extra novel observed-known-free point was
physically reached, and no target was decoded. Dual-panel 19206 and 19207
both physically reached a two-extra-waypoint sequence but no second strict
report; the new motion does not solve those optical occlusions.

The candidate made 10 middle-sweep decisions, actually captured seven
extra side views, two of which yielded accepted first reports. Three weak
raw hypotheses were observed in 19206 (rejected ID poses); the three
development discovery decisions did **not** use a weak pose, so weak-pose
target-directed discovery is not evidenced as successful here. It is
separate navigation-only logic, not a recovery of hidden pose ground truth.
Both negative cases returned without a report despite exploration.

[Locked candidate](../evidence/rescue_discovery_v198/lock.json) ·
[Historical development receipt](../evidence/rescue_discovery_v198/development_summary.json)

## v198 — new independent OOD and original-generator retention

The unchanged locked candidate was compared with v192 budget control on
12 fresh OOD pairs (19800–19811, same explicit six-factor generator as v190
but new seeds) plus 4 fresh original-generator nominal pairs (19880–19883,
one per original kind). All 32 native runs are new. No holdout result was
used for revision.

| Independent OOD, 12 paired cases | v192 budget | New discovery/recovery |
|---|---:|---:|
| Strict positive report and return | 6/10 | 6/10 |
| At least one accepted initial observation | 7/10 | 7/10 |
| Shifted panel | 2/2 | 2/2 |
| Yawed board | 1/2 | 1/2 |
| Long range | 1/2 | 1/2 |
| Dual panel | 0/2 | 0/2 |
| Clear OOD | 2/2 | 2/2 |
| Strict absent | 2/2 | 2/2 |
| Overall strict | 8/12 | 8/12 |
| Actual return | 11/12 | 11/12 |
| False reports on absent target | 0/2 | 0/2 |
| Original contact/grid safety failures | 0 | 0 |
| Selected dynamic RGB | 144 | 158 |
| Native 2 ms steps | 226,700 | 244,300 |
| Conditional reported error median | 3.426 cm (n=6) | 4.653 cm (n=6) |
| Conditional reported error P95 | 8.933 cm (n=6) | 9.050 cm (n=6) |

Median paired elapsed change was **+4.45 s**. Both arms failed the same
stopped-position return boundary on dual-panel seed 19807 (actual final
distance 0.3554 / 0.3544 m, respectively). There is no strict outcome
gain/loss, return gain/loss, initial-accepted-sighting gain/loss, or new
contact/grid event. The candidate made eight guarded middle-sweep captures
with two accepted reports, but those did not rescue cases lacking initial
evidence under the baseline. Five OOD discovery decisions and one recovery
decision were made. **No weak pose hypothesis was available on any new
independent case**, so weak-PnP discovery is not experimentally qualified.

| Fresh nominal original-generator retention, 4 pairs | v192 budget | New candidate |
|---|---:|---:|
| Strict positive | 3/3 | 3/3 |
| Strict absent | 1/1 | 1/1 |
| Overall strict | 4/4 | 4/4 |
| Actual return | 4/4 | 4/4 |
| False reports on absent target | 0/1 | 0/1 |
| Original contact/grid safety failures | 0 | 0 |
| Selected RGB | 46 | 49 |
| Native 2 ms steps | 75,050 | 77,400 |
| Conditional reported error median | 1.256 cm (n=3) | 2.009 cm (n=3) |

This is a small nominal-only original-generator retention check, not a
comprehensive non-regression claim. Original successes remained strict, but
there is no independent goal for which the new policy converts failure into
success. The additional actions have increased cost; these observations
do not justify a default update.

### Independent failure-mode evidence

The four positive OOD failures were identical in both arms:

- 19802 yawed board: no accepted target, generic extra observed-safe goal
  reached but no accepted first pose.
- 19804 long-range: one accepted original observation, initial B extra
  followed by additional recovery waypoint; still no independently verified
  pair despite actual added viewpoint.
- 19806 dual panel: no accepted target, generic discovery viewpoint reached,
  no accepted pose.
- 19807 dual panel: no accepted target and strict return also fails at the
  near-stopped return boundary in both arms.

Across all 16 independent pairs, the baseline selected-camera audit had 23
accepted images, 2 RMS-gate rejections, 20 visible-without-unique-pose frames;
the candidate likewise had 23 accepted frames, but 28 visible-without-unique-
pose frames and no RMS-gate rejection. These are **different selected images
with different physical trajectories**; a smaller raw RMS rejection count
is not evidence of improved pose estimation. The per-frame masks are used
only by the evaluator, and no weak navigation proposal is promoted into
report evidence.

[Independent results](../evidence/rescue_discovery_v198/test_summary.json) ·
[Archive-only first-sighting and failure audit](../evidence/rescue_discovery_v198/failure_audit.json)

![Actual archived trajectories and accepted images from first retained OOD success 19800](../assets/rescue_discovery_v198_paths.png)

![Actual selected frames from independent failed cases, no valid new mission](../assets/rescue_discovery_v198_failures.png)

## Primary work accounting and next research choice

| Stage | New native dynamic runs | New native 2 ms steps | Selected dynamic RGB and segmentation |
|---|---:|---:|---:|
| v196 reconstructed-camera diagnostic (retained rerun) | 0 | 0 | 323 static RGB + 323 static segmentation, separately |
| v197 candidate-only historical development | 12 | 239,450 | 155 / 155 |
| v198 fresh matched independent trials | 32 | 623,450 | 397 / 397 |
| **Total new native physical evidence** | **44** | **862,900** | **552 / 552** |

All 44 primary native runs were numerically valid with no warnings. There
were no new gradients, training, hardware trials, or changes to default
policy. The initial completed v196 static pass before the cloud reset
also reported 323 + 323 images; only its reproduced pass is preserved
with exact receipts, so the table counts retained auditable static
evidence once, not 646 retained frames. Neither audit pass stepped native
physics. All actual new dynamic runs are archived and not repeated.

Reproduce with pinned benchmark assets and environment (MuJoCo 3.3.7,
OpenCV 4.13, original ONNX policy; supported EGL renderer):

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
python -m training_public.rescue_discovery_audit_v196 --cache .asset_cache --data evidence/rescue_budget_v192 --out evidence/rescue_discovery_audit_v196 --workers 2
python -m training_public.rescue_mission_discovery_v198 --cache .asset_cache --out evidence/rescue_discovery_v198 --reference evidence/rescue_budget_v192 --diagnosis evidence/rescue_discovery_audit_v196 --split development --workers 4
python -m training_public.rescue_mission_discovery_v198 --cache .asset_cache --out evidence/rescue_discovery_v198 --reference evidence/rescue_budget_v192 --diagnosis evidence/rescue_discovery_audit_v196 --split test --workers 4
python -m training_public.rescue_discovery_report_v198 --evidence evidence --plot assets/rescue_discovery_v198_paths.png
python -m unittest discover -s tests -p 'test_rescue_discovery_v198.py' -v
```

Use separate output directories for subsequent research rather than
overwriting these frozen artifacts. Render pixel hashes depend on the EGL
implementation.

**Reject default promotion; stop tuning blind motion.** The full-yaw
counterfactual distinguishes camera field-of-view from physical sightline
occlusion and PnP gate failures, but the first guarded exploration policy
does not generalize into new strict successes. A more valuable next stage
would independently test RGB-only **partial-corner/contour hypothesis
generation with calibrated ambiguity** and an optical next-view score
grounded in actual observed image features (including occluder boundaries),
rather than a generic known-free novelty goal or merely more Agent logic.
Keep final target identity, pose gate, absence stress, viewpoint independence
and actual return acceptance frozen. The independent no-initial-pose
cases and dual-panel failure remain unresolved.
