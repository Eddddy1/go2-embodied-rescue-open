# v0.8 actual-state post-recovery route reanchoring

Native MuJoCo simulation continuation of v0.7, not new model training. The unchanged v06 numeric recovery student and pinned 235D terrain reference are used with the original four-waypoint route, physical raised strips and ideal simulator odometry. Both arms receive the same development-selected v07 dynamic perturbation ±20N lateral and ±35 N·m roll torque for .20s at x≥.6m. No hardware, localization robustness or safety claim. New code is Apache-2.0; prior external asset licenses remain intact.

## Method
After the existing v07 stable loaded stance and actual-state handoff, anchor a new local reference line at current recovered XY rather than at the nominal preceding checkpoint. The steering target points toward the outstanding waypoint with a bounded forward angle; if the target is behind/near the actual state, move the steering target forward sufficiently while preserving original physical waypoint acceptance test unchanged. A bounded optional alignment phase uses .10 m/s forward command (zero near the lateral corridor edge) and clamped yaw command ±.65 rad/s until yaw error <.30 rad for eight updates or the scheduled maximum 45 updates. Translation ramps back over 25 steps rather than abruptly accelerating. A candidate may permit one stalled-course reanchor after 150 updates with a temporary reduced translational command until .2m progress; strict route watchdog and corridor termination still apply. All actions use the native gait controller; no change to recovery policy, qpos, qvel, physical model, simulation time or outstanding waypoint index at reanchor. Pre-first-handoff event prefixes are asserted exactly equal between matched arms.

Four candidates preregistered using only eight development cases; selection requires strict aggregate completion improvement and no increase in falls/exits for either terrain family. If none eligible, best-ranked research candidate is fixed for independent validation and test, without promotion. Validation and test repeat the same criterion. All seed cohorts disjoint. Previous v07 and dynamic recovery experiments are kept separate; the v08 dynamic recovery trainee did not improve its own validation, so no new recovery actor is selected here.

## Reproduce
```sh
python -m pip install -r requirements-residual.txt
python -m benchmark.fetch_assets
python -m training_public.terrain_route_replan_v08 --reference-cache .asset_cache/rough_reference_v04 --output training_runs/terrain_route_replan_v08
python -m unittest discover -s tests -p test_terrain_route_replan_v08.py -v
```

## Measured outcomes

| Development arm | Success | Falls | Exits |
|---|---:|---:|---:|
| None | 5/8 | 9 | 1 |
| 0 | 2/8 | 10 | 3 |
| 1 | 4/8 | 9 | 0 |
| 2 | 4/8 | 9 | 0 |
| 3 | 4/8 | 8 | 1 |

None passed development; preregistered ranking selected research candidate 1 (0.55 rad local heading bound, 45 alignment updates, .10 m/s advance, no watchdog retry).

| Split/family | v07 success/falls/exits | v08 success/falls/exits |
|---|---:|---:|
| validation/all | 2/8, 10, 2 | 6/8, 9, 0 |
| validation/fixed | 2/4, 4, 1 | 4/4, 5, 0 |
| validation/irregular | 0/4, 6, 1 | 2/4, 4, 0 |
| test/all | 4/12, 15, 1 | 6/12, 14, 0 |
| test/fixed | 3/6, 7, 1 | 3/6, 7, 0 |
| test/irregular | 1/6, 8, 0 | 3/6, 7, 0 |

Validation completion increases 2→6/8 but fixed-family falls 4→5, failing strict validation. Fresh test completion increases 4→6/12, falls 15→14, exits 1→0, stalls 4→3; recovered falls 11 each and recovery failures 3 each. Irregular success 1→3/6, fixed success 3→3/6. The fresh test gate passes but development and validation fail, so the v07 comparator is retained and v08 remains experimental. No test tuning. 80 actual native rollouts (40 development, 16 validation, 24 test), 3 tests passed. Neither route nor gait default is changed.

Evidence `evidence/terrain_route_replan_v08.json` (full per-case event receipts) and `evidence/terrain_route_replan_v08_traces.csv.gz` (validation/test per-update traces). Exact pre-first-handoff event prefix assertions passed for all 20 paired validation/test trials.


[Selected native replay](../assets/terrain_route_replan_v08_demo.mp4), 12.56s, seed 8302: v0.7 stalls, v0.8 completes. Replay compares exact event list, final position, time and recovery receipt against the original test, not an additional trial. This is an illustrative selected case, not aggregate proof.
