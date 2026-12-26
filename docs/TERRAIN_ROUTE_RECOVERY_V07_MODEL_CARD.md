# v0.7 continuous route, dynamic perturbation and recovery handoff

This is an original native MuJoCo simulation integration experiment. Four sequential waypoints and existing public raised strips (nominal and irregular skewed/high distributions) form a known route; simulator pose provides ideal odometry. The existing 235D rough terrain actor uses actual simulated downward range rays, not a map-free sensor inference claim. The existing v0.5 decoupled guidance is extended into the local line segment frame. Physical strips are collider geometry; there is no victim detection, route discovery or real-world safety claim. The external pinned gait actor is fetched under its original license; the project-owned v06 numeric recovery student is reused unchanged. No new network training occurs in this integration experiment.

A lateral force and roll torque are applied at the robot base using MuJoCo xfrc_applied for a bounded number of control updates, from x≥0.6 m; each step includes ten 2ms physics substeps. The sign alternates by seed parity; world axes, magnitudes, duration and actual applied updates are reported. Development-only calibration chooses the first (weakest listed) pulse producing falls in at least half of four development trials without exits; if none qualifies, it chooses the most falls and least exits and explicitly reports that failure. Fresh paired route seeds are disjoint. Arms: natural navigation without perturbation/recovery; perturbed identical navigation ending at detected fall; perturbed navigation with recovery enabled. The natural arm is a contextual control, while the latter two are paired on exactly the same physical initial state and pulse.

Fall detector requires three consecutive gait updates below .55 upright or .19 m base height, after startup and after pulse completion. Enter a 20-update physical folded-leg settle, then run the existing v06 45D student under its original observation/PD/target scaling, no pose injection, no reset or teleport. Require upright >.94, local base-ground height .24–.43 m measured by physical ray, speed <.18 m/s, angular speed <.4 rad/s, ≥3 feet loaded above 1N and displacement <.65m for 50 continuous updates (1 s). Recovery capped at 220 updates after settle, and at most two attempts following separate falls; failed recovery terminates. Handoff resets only controller action histories and command ramp, not MuJoCo state; actual qpos/qvel/time are asserted unchanged, and joint targets blend from actual recovered values over 15 updates. The waypoint index persists. Physical progression remains on same MjData. Route bounds |y|≤.8, x∈[-.5,5), timeout 32 s. No safety guarantees or hardware use.

## Reproduce
```sh
python -m pip install -r requirements-residual.txt
python -m benchmark.fetch_assets
python -m training_public.terrain_route_recovery_v07 --reference-cache .asset_cache/rough_reference_v04 --output training_runs/terrain_route_recovery_v07
python -m unittest discover -s tests -p test_terrain_route_recovery_v07.py -v
```

The config fixes the key criteria, development and test seeds. No test-dependent model/perturbation tuning. Raw event receipts include force pulse, waypoints, falls, recovery stance and handoff state, elapsed time and nonfoot contacts. Per-update traces are separate.

## Actual paired results

Development selected ±20 N lateral world force and ±35 N·m world roll torque for 10 updates (.20 s), 4/4 induced falls and no exits. The first fall and every preceding event exactly match all 12 paired no-recovery and recovery trials.

| Arm | Route successes | Falls | Recovered falls | Waypoints | Mean elapsed s |
|---|---:|---:|---:|---:|---:|
| natural | 5/12 | 3 | 0 | 34/48 | 8.16 |
| no_recovery | 0/12 | 12 | 0 | 9/48 | 1.78 |
| recovery | 1/12 | 15 | 9 | 22/48 | 11.14 |

All 12 perturbed no-recovery trials terminate at fall. Recovery enabled: 9 of 15 detected fall events reach stable stance, one route completes (fixed seed 7103), 2 terminate outside corridor, 4 fail recovery criteria and 5 stall after recovery. Natural control completes 5/12; all five successes are fixed terrain. Irregular natural gait remains weak. The result provides one continuous native proof-of-execution, not robust route reliability. No default promotion or real-robot claim.

All 3 tests passed, including actual native wrench cleanup and paired identical pre-fall prefix. Raw per-case receipts `evidence/terrain_route_recovery_v07.json`; compressed per-update state/contact traces `evidence/terrain_route_recovery_v07_traces.csv.gz`.
