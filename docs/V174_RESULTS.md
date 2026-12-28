# v172–v174: independent virtual optical report qualification and causal observation replay

## Question

Previous equal-budget virtual pan improved actual observation opportunity, but the calibrated report gate had been learned on a different static image domain: v171 had 21/32 valid raw poses rejected among sufficiently visible static positive candidates. A positive-only diagnostic is insufficient to loosen the threshold. This experiment uses independently seeded, actual native moving-camera observations and **exposed negative boards** to qualify a candidate, then locks it before running new independent test scenes.

The benchmark still uses a simulated 24 cm instrumented marker, not human/victim identification, actual hardware, or a complete rescue mission. The original physics, 72 noisy LiDAR values, .55 m map clearance, original live guards, v82 censored occupancy CensorTracker, 38 s deadline, physical .35 m goal tolerance and frozen PPO are unchanged. Visual markers are noncollision geometry invisible to the physics navigation rays. Three actual virtual pan views 0°, ±65° at the v171 optical center are rendered at each .5 s simulation sample. The physical trajectory is identical among replay comparisons, because the observer has no control authority.

The predeclared seed groups are dynamic calibration 17200–17219, dynamic independent test 17400–17419 (12 target-present and 8 absent per split; four map families), static calibration 17280–17315, static independent test 17480–17515 (12 target-positive and 24 negative scene groups per split × 3 preset static poses). Static groups use actual native body camera and robot visual meshes; positive near/far/oblique; negatives valid other dictionary ID, one-bit and two-bit modified target code and random pattern. Marker geometry and static viewpoints specified by seed *before* image capture. Static group rendering uses fresh MjData plus `mj_forward`, no integrated dynamics. For negative static boards, evaluator-only projected visibility and masks measure whether the non-target board is actually observable; they do not label it as the target or feed it to RGB detection. Static pose errors are not odometry estimates.

Preregistered protocol SHA `56927caa1a4d255bffc91a4b4e24392af6b552b24cd318fb99ce656f14266402`. Earlier v165/v168/v171 source and gate locks are preserved unchanged. The dynamic observer stores actual RGB-derived raw unique-ID pose, corner geometry/size/reprojection and original baseline report. True camera projection, target geometry, physical status and offline errors are distinct evaluator fields. The pose candidate is always derived from actual RGB, known calibration and known mount; not from true geometry.

## Gate and scheduler

The original gate is v165 full-resolution minimum side 0 px, reprojection RMS ≤0.25 px, border ≥2 px. The fixed 60-combination calibration grid tests side 0/8/12/16 px, RMS .25/.50/.75/1/1.5 px, border ≥2, optional normalized RMS/side .02/.04 or unbounded. Comparisons require positive-depth unique target-ID pose. Candidate selection only uses calibration data and requires zero false report scenes in both dynamic and static groups; each has at least four negative scenes and three positive reported scenes; first-report relative position P95 ≤.20 m and bearing P95 ≤5°, dynamic estimated world XY P95 ≤.20 m. Prefer more reported dynamic cyclic scenes, then static scenes, then error and deterministic threshold tie-break. All rate/error statistics are scene-level except explicitly reported correlated frame counts. Zero observed false report scenes is not proof of safety.

Same actual rendered images are used in four schedules:
- front-only 2 Hz;
- cyclic front/left/right 2 Hz;
- causal revisit 2 Hz: if the **previous actually selected** unique raw pose was rejected by the gate, choose the same prior view once more (no consecutive repeated revisit, resume cyclic; after a report return to cyclic);
- all three 6 Hz, an explicit 3× image-budget observation upper bound.

The revisit decision reads only the previous selected raw receipt and past acceptance; it never examines current unselected images, future detections or evaluator labels. It does not move the robot. A candidate revisit schedule can be selected only if it produces a strict superset of positive calibration reports with no eligibility failure. Candidate gate and schedule lock precedes independent test rendering. The gate × scheduler factorial separates optical acceptance from additional/correlated sample choice; all-view extra budget is reported separately. This is a causal counterfactual observation replay on the actual physical simulation trajectory, not a real pan motor or latency-qualified hardware system.

## v172 actual independent calibration data

20 dynamic normal-origin simulation trials, 316,070 native 2 ms steps, all numeric-valid; physical goal reached in 13 and timeout in 7. Actual 3,810 RGB and 7,620 paired segmentation renders. 36 independent static scene groups (108 RGB, 216 masks, zero dynamics); all 12 positive scenes have fully qualified projected boards and all 24 non-target boards have qualified actual exposure. Original gate reports 12/12 static positive scenes, 32/36 correlated positive frames; raw reports 36/36. No raw pose or report in the 24 static negative groups or 8 dynamic negative groups.

## v173 source-locked calibration

57/60 gate combinations pass the predeclared calibration constraints. Selected index 39: minimum marker side **12 px**, RMS ≤ **1.0 px**, border ≥2 px, no normalized RMS cutoff; independently evaluated cyclic acquisition retained. This is a joint acceptance rule, not merely relaxation of the .25 px residual. The selected gate improves equal-budget calibration report 3/12→5/12 (scene gains 17208 and 17209, no loss), goal+report 1/12→3/12, conditional relative position P95 2.75→2.73 cm and estimated planar-world XY P95 2.51→2.55 cm. On the same actual paths, 7/12 positive scenes had a qualified view, five had a valid raw pose. The candidate reports all five. Static 12/12 scenes remain, 36/36 positive frames; no false reports. Candidate revisit has no trigger after first accepted report on these data, while baseline revisit makes three attempts with no extra report scene. Cyclic is retained before the independent test. Locked candidate SHA `b79f9a7ffbec23272c5c920d0f30df4f6017307239821bef88a3a495987e1b56`; hash of both calibration data archives and the calibration source is in the lock.

## v174 genuinely fresh locked test

20 dynamic native attempts, 316,050 native 2 ms steps, all numeric-valid; 3,807 RGB and 7,614 segmentation renders. Static 36 scene groups, 108 RGB and 216 masks, zero dynamics. All four dynamic replay schedules use identical physical trajectories: **12/20 physical goals, 8/20 timeouts; 7/12 target-positive physical goals**. None of those trajectories is changed by the optical report. No fall/obstacle-contact/out-of-bounds in this cohort.

| Actual dynamic test metric | Baseline front 2Hz | Baseline cyclic 2Hz | Candidate cyclic 2Hz (locked) | Baseline revisit 2Hz | Candidate revisit 2Hz | Candidate all 6Hz |
|---|---:|---:|---:|---:|---:|---:|
| Captured frames | 1,269 | 1,269 | 1,269 | 1,269 | 1,269 | 3,807 |
| Qualified actual view scenes | 3/12 | 7/12 | 7/12 | 7/12 | 7/12 | 7/12 |
| Positive report scenes | 2/12 | 3/12 | **4/12** | 4/12 | 4/12 | 5/12 |
| Joint positive report + unchanged physical goal | 0/12 | 2/12 | **3/12** | 3/12 | 3/12 | 3/12 |
| Positive accepted correlated frames | 3 | 18 | 34 | 19 | 34 | 105 |
| Absent scene reports | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| Causal revisit triggers | 0 | 0 | 0 | 3 | 1 | 0 |

Raw cyclic reports 5/12, raw all-view 5/12; raw is not the calibration-locked rule and is not promoted. Candidate gains one independent scene (17411) over baseline cyclic, no lost scenes. Relative first report conditional: baseline cyclic n=3, median .81 cm, P95 .91 cm; candidate cyclic n=4, median 1.58 cm, P95 **6.40 cm**; estimated XY baseline median .84 cm/P95 3.78 cm vs candidate median 3.36 cm/P95 **6.50 cm**. Candidate retains the predeclared .20 m bar but accuracy tails worsen. Candidate raises the allowable RMS while adding a minimum-side constraint, which yields an earlier but less accurate report in some cases. For example, 17404 baseline first accepted at 3.5s, error .19 cm relative; candidate at 2.0s, error 7.13 cm relative. Scene 17411 candidate first report at 12.5s from left, relative 2.25 cm / estimated XY 2.61 cm, physical goal reached. Baseline revisit reports this same scene at 13.0s with 0.85 cm relative / 1.12 cm XY, but was **not selected by calibration**, so treat as factorial evidence, not a post hoc switch.

Independent positive report Wilson intervals baseline 8.89–53.23%, candidate 13.81–60.94%. The paired result is one gain and zero losses in twelve scenes; this is not a large-sample statistical claim. The locked candidate passes the predeclared experiment-specific criteria (no qualification failures), but is a limited simulation research candidate, not a changed default, safety proof or hardware-ready system. Dynamic absent 0/8 means the upper Wilson 95% bound remains 32.44%. All 24 exposed static hard negatives have qualified non-target board views, including other valid ID, one-bit/two-bit near-code, and random patterns. Static locked test 12/12 positive both gates, 34→36/36 correlated positive reported frames, 0/24 absent scene reports (0/72 frames), upper Wilson 13.80%; relative position P95 5.50 cm unchanged. Descriptive independent dynamic+static absent 0/32 scene groups (different domains, not a pooled statistical validation; Wilson upper ≈10.72%).

Dynamic all-view actual valid raw poses 110 frames across five scene groups. Original gate accepts 56, candidate 105, without changing observation/physics. At cyclic budget, 5/12 have some raw valid pose, selected gate reports 4; the remaining raw-only case 17405 is a physical TIMEOUT, not an unqualified real goal result. Seven of 12 target-present scenes ever have sufficiently unobscured qualified views; only five see a valid raw target pose even under all views. Optical gate and scheduling cannot solve the other scenes by themselves.

## Judgment

The candidate gate has a modest, honest independent gain and passes the specified limited optical simulation criteria; the increased error and very small scene populations should be explicitly carried forward. We do not lower requirements after observing the test. Causal same-view revisit yields one gain for the old gate on this test but not calibration and no gain with the selected gate; do not replace the cyclic default on that evidence. Additional capture budget adds one report scene over candidate cyclic, but no joint report-plus-goal improvement here. Avoid a third gate-sweep cycle, and move to a separate navigation failure study on **grid-feasible but physically timed-out** routes, maintaining the original physical guards, range-only occupancy and goal. In particular, avoid claiming that the virtual marker module validates detection of people, real robot camera hardware or rescue readiness.

## Counts and reproduction

40 primary actual normal-origin dynamic simulations, **632,120 native 2 ms steps**, 40 numeric valid, 7,617 RGB /15,234 segmentation renders. In addition, 72 independent static groups, 216 RGB /432 segmentation renders, zero native integration steps. Zero gradient updates. No prior test scenes are used in calibration; all source and data locks, per-frame RGB-derived raw candidate poses, offline label/error receipts, fixed selected-view traces, actual sampled dynamic RGB/masks and **all** static stimulus RGB/masks are preserved.

```bash
python -m pip install -r requirements-training.txt -r requirements-marker.txt
python -m benchmark.fetch_assets --cache .asset_cache
export MUJOCO_GL=egl MESA_SHADER_CACHE_DIR=/tmp/go2_marker_mesa
for mode in dynamic static; do
  python -m training_public.rescue_marker_qualify_v172 --cache .asset_cache \
    --split cal --mode "$mode" --out evidence/reproduced_qualification --workers 4
done
python -m training_public.rescue_marker_qualify_v173 --path evidence/reproduced_qualification --mode calibrate
for mode in dynamic static; do
  python -m training_public.rescue_marker_qualify_v172 --cache .asset_cache \
    --split test --mode "$mode" --out evidence/reproduced_qualification --workers 4
done
python -m training_public.rescue_marker_qualify_v173 --path evidence/reproduced_qualification --mode test
python -m training_public.rescue_marker_qualify_analysis_v174 --path evidence/reproduced_qualification --montage /tmp/qualification.png
python -m unittest discover -s tests -p 'test_rescue_marker_qualify_v174.py' -v
```

The actual native RGB illustration labels selected gate-change examples and fixed negative/positive static seeds. The original repository scope and licensing remain unchanged. No proprietary datasets, actual person identities, or new model weights are included.
