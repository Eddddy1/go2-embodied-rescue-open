# v0.12 finite-target continuous known-map route

The v0.11 learned turn-only adapter passed isolated and sequential checks but its obstacle route failed, stopping at every near A* point. This experiment preserves its original numerical motion model, 235D gait and learned turn-only command selector; no new training. Original v09 tall colliders, fixed/irregular rubble, ideal MuJoCo odometry and known map, no injected push. The physical 500Hz obstacle-contact guard (>1N) is reused, with per-native-control fall/exit/time guard. No pose or simulator reset during motion.

A single known-map A* path on the original footprint-proxy inflated grid is greedily simplified into line-of-sight segments, rather than stopping at every .05m grid point. Each actual line is checked for clearance before and after turn. Turn commands use frozen learned adapter; straight speed stays above the tested locomotion dead zone until near a true corner/final target, with measured cross-track and yaw feedback. Measured forward momentum sets an early brake distance; original zero-command gait brake (not direct stand interpolation) must reach a stable stop. Shallow direction changes may be crossed continuously. Boundary correction constrains commanded predicted lateral motion; not a swept-volume guarantee. If physical pose drift loses nominal clearance, stop rather than redefining a success. Actual state is never teleported. All three parameters predeclared and calibrated only on separate development seeds; fresh validation/test compare existing v11 turn-only route on exact same seeds and original geometry. No substitute easier geometry, no promotion.

Run:
```sh
python -m training_public.terrain_continuous_route_v12 --reference-cache .asset_cache/rough_reference_v04 --output training_runs/terrain_continuous_route_v12
python -m unittest discover -s tests -p test_terrain_continuous_route_v12.py -v
```

## Actual measurements

| Development candidate | Complete | Falls | Exits | Contacts |
|---|---:|---:|---:|---:|
| 0 | 0/4 | 0 | 0 | 0 |
| 1 | 0/4 | 0 | 1 | 0 |
| 2 | 0/4 | 0 | 0 | 2 |

First configuration selected by predeclared ranking (0.50m/s, .09m braking base, .35s braking prediction, cross tolerance .16m, turn threshold .35rad).

| Independent split/arm | Complete | Falls | Exits | Contacts | Mean final x m |
|---|---:|---:|---:|---:|---:|
| validation/v11 | 0/6 | 1 | 2 | 0 | 0.911 |
| validation/v12 | 0/6 | 0 | 0 | 0 | 0.650 |
| test/v11 | 0/8 | 0 | 0 | 4 | 1.337 |
| test/v12 | 0/8 | 1 | 0 | 0 | 0.431 |

Validation v12 stops in LOST_CLEARANCE 5/6 and WAYPOINT_MISS 1/6. Test v12 contacts drop 4→0 versus v11, but 1 fall, 3 lost-clearance stops, 4 waypoint misses, and 0/8 completion. The first major corner is often reached with y≈.40–.49m instead of planned .50m; the following segment is not clear under the same inflated footprint mask, and the controller deliberately refuses to drive it. Zero contacts therefore do not establish successful navigation. Both independent gates fail. 40 actual native rollouts, 3 unit tests pass, raw receipts including traces compressed as `evidence/terrain_continuous_route_v12.json.gz`. No default promotion or successful v12 replay video.
