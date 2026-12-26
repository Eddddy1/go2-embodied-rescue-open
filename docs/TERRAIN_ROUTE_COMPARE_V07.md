# Independent second continuous recovery route cohort

Same fixed four-waypoint route, physical native simulator, calibrated ±20 N lateral and ±35 N·m roll torque pulse for .20s, unchanged gait, existing v06 student and handoff rules as the first v0.7 experiment. Fresh locked seeds 7201–7206 fixed and 7211–7216 irregular; disjoint from its development and first cohort. Independent v07 dynamic-fall retraining did not improve its own validation, so no exploratory checkpoint is selected or evaluated here. No test-driven changes.

| Arm | Success | Falls | Recovered falls | Waypoints | Mean elapsed s |
|---|---:|---:|---:|---:|---:|
| no_recovery | 0/12 | 12 | 0 | 9/48 | 1.80 |
| v06_student | 8/12 | 12 | 9 | 37/48 | 9.81 |

Second cohort recovery status: 8 complete, 2 recovery failed, 1 exit, 1 stall. All 12 matched pre-recovery event prefixes agree exactly. The first independent cohort achieved 1/12 completion, this second 8/12: substantial sensitivity to generated layouts and initial conditions. Together (same protocol, independently fixed seeds) 9/24 routes complete with recovery vs 0/24 without, 18 sustained loaded-stance recoveries in 27 detected fall events; no robust performance claim or default promotion.

Raw receipts `evidence/terrain_route_compare_v07.json`, compressed traces `evidence/terrain_route_compare_v07_traces.csv.gz`.

Reproduce: `python -m training_public.terrain_route_compare_v07 --reference-cache .asset_cache/rough_reference_v04 --output training_runs/terrain_route_compare_v07`. The primary route unit/native tests cover the shared state machine.
