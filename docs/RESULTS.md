# Experimental results

## Reproducible native MuJoCo evaluation (2026-12-25)

The benchmark loads the public 12-actuator Unitree Go2 MJCF and the separately licensed third-party proprioceptive PPO locomotion actor in native MuJoCo. Physics integrates motor torques at 500 Hz; the policy is called at 50 Hz. The navigation comparison is goal-heading control with no global path (Direct) versus A* over a **known-layout oracle map** plus waypoint tracking (A*). Both use the same actor, controller limits, initial perturbations and termination rules. This is not a LiDAR-based closed-loop perception test.

- **24 trials:** 4 layouts × 3 initial-condition seeds (11, 22, 33) × 2 methods.
- Initial position jitter ±0.07 m in each axis and initial yaw jitter ±0.10 rad. Goal at (3.6 m, 0 m), radius 0.35 m; 20 s timeout.
- Success requires reaching the goal before fall, contact with an obstacle, leaving the map, or timeout. Fall criterion: base height below 0.19 m or up-axis cosine below 0.55 after initialization. Raised terrain contact itself is allowed.
- Versions: Python 3.12.16 / MuJoCo 3.3.7 / ONNX Runtime 1.23.2 / NumPy 2.3.5. CPU inference.

| Layout | Direct success | A* success | Mean A* successful time |
|---|---:|---:|---:|
| Open floor | 3/3 | 3/3 | 12.35 s |
| Single barrier detour | 0/3 | 3/3 | 14.82 s |
| Two staggered barriers | 0/3 | 3/3 | 16.42 s |
| Low raised rubble strips (5, 9, 13, 7 cm) | 0/3 | 0/3 | — |
| **Total** | **3/12 (25%)** | **9/12 (75%)** | — |

Direct: 6 obstacle contacts, 3 falls, 3 successes. A*: no obstacle contacts, 3 falls, 9 successes. A second independent download/cache setup reproduced the open-layout A* seed-11 smoke result exactly (12.42 s; 3.367 m path). The small evaluation shows the benefit of global geometric routing under the oracle-map conditions, not statistical generalization. No model retraining was performed. [Actual demo video](../assets/demo.mp4) shows A* detour success and rubble failure (seed 11); recorded reruns matched the respective trial outcomes and times. Full per-trial data: [JSON](../evidence/results.json), [CSV](../evidence/trials.csv).

### Failure analysis

- Direct guidance cannot avoid the geometric barriers; it contacted an obstacle in all six barrier/slalom trials. A* avoids these contacts using the known map and clearance.
- Open-floor A* takes longer than the direct route because its waypoint tracking is conservative; compare only completed trials.
- All six rubble trials fell. The elevated strips are treated as traversable in the oracle map, and the proprioceptive locomotion policy has no terrain observation. The results are consistent with a locomotion/support mismatch across contact transitions; they do not establish its unique cause. Next: derive traversability from height/normal observations, evaluate lower-height/speed sweeps and add recovery/terrain-aware locomotion. Do not claim rubble traversal is solved.
- The maps, poses and layouts are supplied by the simulator. No sensor-only SLAM or real-world robustness was evaluated; this study does not measure victim detection.

## Independent offline planner tests

27/27 unit tests passed for the separately maintained A*/DWA, map, freshness and command-request logic. Its synthetic demonstration finds a 5.114 m path with 50 grid waypoints and rejects an unknown-space goal. The MuJoCo benchmark uses the A* global planner and a waypoint tracker; **DWA is not the local controller used for the 24 trials**.

## Scope of historical material

This public release reports only its newly reproduced, public-asset evaluation. Earlier private research results, training material and raw receipts are not redistributed.
