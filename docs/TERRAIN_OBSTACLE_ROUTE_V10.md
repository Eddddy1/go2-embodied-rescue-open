# v0.10 footprint-aware obstacle route (experimental)

Original v0.9 tall-box dimensions, existing fixed/irregular rubble families, same native 235D gait, original v06 recovery student, same dynamic pulse and no physical state resets. Ideal MuJoCo odometry and range-sensor proxy, no real-world claim. The known-map arm uses original obstacle rectangles; the range-map arm inflates only horizontal measured hit cells (unknown treated as traversable, ideal dedicated obstacle geometry group). Both now estimate bounded footprint from actual initial feet (sphere centers and radius) and conservative body proxy, inflate obstacles by that longitudinal/lateral envelope and shrink the allowed center corridor from ±.8m. This is a static engineering proxy, not proof of full articulated swept-volume clearance under arbitrary yaw/contact. The physical 500 Hz obstacle-contact termination remains unchanged.

Grid .05m, bounded A*, rejects blocked goal rather than snapping it to another location; no diagonal corner cutting. New finite target controller uses direct distance-scaled world velocity rather than stale infinite-line forward speed, reduces commanded speed at yaw error, limits yaw target, and biases measured lateral velocity/position inward at the boundary. Replan every ten native updates or on approach to target, actual recovered state remains unchanged. No new policy training; two fixed development speeds and joint selection across known/range, independent fresh validation/test seeds. Original v09 known/range comparators and corrected v10 arms share original geometry and disturbance protocol. Strict aggregate completion gain plus per-family no fall/contact/exit regression, no default promotion.

Reproduce:
```sh
python -m training_public.terrain_obstacle_route_v10 --reference-cache .asset_cache/rough_reference_v04 --output training_runs/terrain_obstacle_route_v10
python -m unittest discover -s tests -p test_terrain_obstacle_route_v10.py -v
```

## Measured result

| Development speed | Known success/contact/exit | Range success/contact/exit |
|---|---:|---:|
| 0.36 | 0/0/2 | 0/2/2 |
| 0.52 | 0/1/0 | 0/2/2 |

Selected .36 m/s by fixed lexicographic rank prioritizing contact reduction.

| Split/arm | Success | Falls | Recovered | Contact stop | Exit |
|---|---:|---:|---:|---:|---:|
| validation/v09_known_map | 0/6 | 6 | 2 | 4 | 1 |
| validation/v09_range_map | 1/6 | 7 | 3 | 5 | 0 |
| validation/v10_known_map | 0/6 | 6 | 3 | 0 | 3 |
| validation/v10_range_map | 0/6 | 6 | 3 | 0 | 3 |
| test/v09_known_map | 0/6 | 4 | 2 | 5 | 1 |
| test/v09_range_map | 2/6 | 5 | 3 | 3 | 0 |
| test/v10_known_map | 0/6 | 5 | 3 | 0 | 4 |
| test/v10_range_map | 0/6 | 4 | 1 | 2 | 3 |

Both candidate gates fail. Known-map test contact stops decrease 5→0, but exits 1→4 and no route completion. Range test contact stops 3→2 but exits 0→3 and successes 2→0. Physical collision avoidance improvement alone is insufficient. Examination of receipts shows exits or stalls commonly occur after the disturbance, before traversing either tall box; a finite target command may not maintain gait locomotion in the narrow bypass and post-push lateral excursions can exceed the center corridor. This is observational, not a causal claim. Original geometric planner proxy can construct a path, so no easier geometry substituted. Neither corrected planner is promoted. 64 actual native trials: 16 development, 24 validation, 24 test. Three tests pass; CLI execution completed. Full per-case receipts including actual initial foot extent, planning envelope, failure counts and force events: `evidence/terrain_obstacle_route_v10.json`. No observed success to render as successful v10 demo.
