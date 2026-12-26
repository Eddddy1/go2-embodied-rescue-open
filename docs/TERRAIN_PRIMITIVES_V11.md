# v0.11 measured motion primitives (simulation only)

The v0.10 no-push obstacle failure motivates separating turn, straight motion, and braking. The same pinned 235D terrain gait is retained. Actual simulated odometry and measured terrain scans are ideal simulation proxies. No new policy training or robot-control claim. On physically identical fixed/irregular rubble without tall boxes, perform a closed-loop ±.55 rad heading turn (low commanded forward velocity), then .55 m straight world-heading tracking with measured cross-track feedback, then stop. The experimental brake interpolates the prior actual target to default standing joint pose with native PD; comparator commands zero velocity to the original gait actor. A stop requires 25 consecutive updates of upright, low linear/angular velocity and ≥3 loaded feet, with ≤.22m drift. Turn must achieve <.13rad heading error and low angular velocity for eight updates and ≤.30m displacement, straight requires forward distance, ≤.20m cross-track and ≤.30rad yaw error. No reset/teleport between these primitives. Initial seed randomized native state only; test begins at ordinary course start, not an arbitrary prevalidated recovery posture.

Four candidate command sets on development-only seeds; fixed selection ranks successful sequences, fewer falls/exits, straight and turn count. Independent validation/test compare original zero-gait brake and standing-PD transition. Only if stand-brake sequence passes preregistered gate (at least half sequences complete, zero fall/exit in each independent split) is an exploratory no-push obstacle route attempted on separate seeds and original tall-box geometry, with bounded finite A* target lookahead and explicit turn→walk→brake, matched v09/v10 baseline arms. No substitute easier geometry or default promotion.

Reproduce:
```sh
python -m training_public.terrain_primitives_v11 --reference-cache .asset_cache/rough_reference_v04 --output training_runs/terrain_primitives_v11
python -m unittest discover -s tests -p test_terrain_primitives_v11.py -v
```

## Measured findings

| Development candidate | Turn | Straight | Complete | Falls/exits |
|---|---:|---:|---:|---:|
| 0 | 2/4 | 2/4 | 1/4 | 1 |
| 1 | 2/4 | 2/4 | 1/4 | 1 |
| 2 | 4/4 | 4/4 | 0/4 | 4 |
| 3 | 2/4 | 2/4 | 0/4 | 2 |

Selected candidate0 (turn forward0, yaw limit.55 rad/s, straight .55m/s, stand ramp20 updates).

| Independent set / brake | Turn | Straight | Complete | Falls/exits |
|---|---:|---:|---:|---:|
| validation/zero_gait | 2/6 | 2/6 | 2/6 | 0 |
| validation/stand | 2/6 | 2/6 | 0/6 | 1 |
| test/zero_gait | 2/6 | 2/6 | 2/6 | 0 |
| test/stand | 2/6 | 2/6 | 1/6 | 1 |

Turn failure is direction-dependent: all negative-yaw odd seeds in both independent splits plateau about .15rad residual, above preregistered .13rad tolerance, while positive yaw even seeds pass. Translation drift ~.03m, not the dominant initial turn failure. Subsequent forced default standing interpolation caused falls; the zero-gait comparator did better. Strict gate fails; original obstacle route was deliberately not attempted and no easier layout substituted.

## Separate independent straight/brake probe

Fresh 11501–11503 fixed and 11511–11513 irregular cases, same selected .55m/s heading-lock and no preceding turn. Both arms reached straight distance 6/6; original zero-reference command brake succeeded 6/6, forced stand interpolation 0/6. Exact matched straight metrics asserted. This isolates poor standing-target handoff, rather than failure solely due to turn. Actual native sequence trial count 40 + direct probe12 =52. Three primitive tests pass.

Receipts `evidence/terrain_primitives_v11.json`, `evidence/terrain_primitive_direct_v11.json`. Direct probe entry point: `python -m training_public.terrain_primitive_direct_v11 --reference-cache .asset_cache/rough_reference_v04 --output training_runs/terrain_primitive_direct_v11`. No successful obstacle route evidence, no new weight, no promotion.
