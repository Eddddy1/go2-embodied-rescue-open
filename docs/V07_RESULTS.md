# Go2 v0.7 — dynamic fall recovery and continuous navigation

This phase extends the v0.6 static side-roll benchmark into actual native MuJoCo walking, physical perturbation and falls, then attempts recovery without resetting the robot and continuation along a route. Every experimental arm remains simulation-only. No real robot, physical rescue, victim identification, safety, or hardware deployment claim. Original private sources/models/data stay private. No external original tensors are distributed.

## 1. Actual walking-fall dataset and teacher-supervised continuation

176 physical walking/perturbation attempts (both world lateral signs, native contact/terrain); 168 eligible still-fallen states after passive settle. Save trigger and post-settle full MuJoCo integration vectors for **all attempts**, in five compact native NPZ shards plus force/impulse, status, history and state-hash manifests. Entire per-step histories can be regenerated; original hashes are preserved. This is deliberately induced falling, not a natural fall-rate estimate.

| Group | Attempts / eligible |
|---|---:|
| Train | 48/44 |
| DAgger | 24/22 |
| Validation | 24/23 |
| First fresh test | 40/39 |
| Separate symmetry diagnostic test | 40/40 |

Continue v0.6 student on actual dynamic-fall states via BC: 9,511 native teacher labels, 1,295 updates; DAgger 4,840 labels, 1,400 updates. Total 14,351 generated action labels and 2,695 gradient updates. Native, not new independent PPO. Validation v0.6, v0.7 BC and DAgger all 11/23: retain original v0.6 checkpoint (identical model bytes). Test:

| Method | Strict recovery /39 | Force −Y /20 | Force +Y /19 |
|---|---:|---:|---:|
| Same-PD direct stand | 5 | 2 | 3 |
| Frozen external plain PPO teacher | 18 | 0 | 18 |
| Existing v0.6 BC student | 18 | 0 | 18 |
| v0.7 continued BC | 18 | 0 | 18 |
| v0.7 continued DAgger | 18 | 0 | 18 |

All learned arms finish upright >.94 in 38/39 cases, but all 20 negative-Y cases exceed the fixed .65 m displacement bound. The failure is **bounded recovery**, not just inability to stand. The originally selected model is unchanged, both experimental continuation checkpoints retained. Compact checkpoint/state replay exactly matches all original selected test receipts.

In a separate fresh mirror diagnostic, original teacher 20/40 strict, v0.6 student 19/40, mirrored teacher 23/40; it improves the negative direction 0→6/20 but regresses positive 20→17/20. No promotion. [Dynamic-fall model card](terrain_dynamic_recovery_v07_model_card.md) · [Compact state dataset](../evidence/dynamic_fall_v07_data).

## 2. Continuous navigation→physical fall→recovery→navigation

Multi-waypoint native route with fixed and irregular raised strips, known route and ideal simulator pose, decoupled 235D terrain gait, unchanged v0.6 student. Development-only calibration selects a 0.20 s bounded ±20 N lateral and ±35 N·m roll wrench. Same initial state and applied perturbation paired with/without recovery, exact matching event prefixes before recovery. No pose reset or teleport during each route. Recovery requires ≥1 s stable loaded stance, no more than two attempts, then blend joint targets while preserving the current physical state and waypoint index.

| Independent cohort | No recovery | Recovery enabled | Recovered fall events |
|---|---:|---:|---:|
| First | 0/12 | 1/12 | 9/15 |
| Second (new locked seeds) | 0/12 | **8/12** | 9/12 |
| Combined same-protocol cohorts | **0/24** | **9/24** | **18/27** |

Reached waypoints: 18/96 without recovery → 59/96 with recovery. First natural no-push route control 5/12 (3 falls), not paired with the induced-force condition. Severe seed/terrain sensitivity persists: first vs second cohort 1/12→8/12, not a robust reliability estimate. All transitions preserve physical qpos/qvel/time; selected seed 7103 actually finishes four waypoints in 9.34 s. State machine does not discover a route or recognize people. [First route experiment](TERRAIN_ROUTE_RECOVERY_V07_MODEL_CARD.md) · [Independent second cohort](TERRAIN_ROUTE_COMPARE_V07.md) · [Selected native video](../assets/terrain_route_recovery_v07_demo.mp4).

## 3. Broader terrain stress tests and high/low-level integration

Five unchanged low-level arms × 40 new independent scenes = **200 native trials** across legacy irregular, offset rigid blocks, inclined strips, low traction, noisy height rays. All paired initial geometry/state hashes match.

| Arm | Completion /40 | Falls | Exits |
|---|---:|---:|---:|
| 45D frozen | 7 | 24 | 0 |
| 235D terrain reference | 15 | 13 | 8 |
| v0.5 decoupled | 23 | 11 | 0 |
| v0.5 combination | **26** | **5** | 3 |
| v0.6 contact risk | 24 | 11 | 0 |

The decoupled and v0.6 contact-risk arms each complete 8/8 noisy-ray cases without exits/falls, but all candidates fail strict per-family risk gates in the new broader domain. The previous 15/15 smaller result is not general. [Broad terrain study](TERRAIN_GENERALIZATION_V07.md).

New learned high-level GRU / low-level gait bridge with physical low strips plus tall rotated barriers, ideal integrated odometry and simulated range rays, no known layout input to the high-level network. Four same-seed arms ×24 = 96 native routes. GRU+45D frozen 11/24, GRU+235D 10/24 (falls 10→3, but 9 exits and 2 contacts); heuristic+45D 13/24, heuristic+235D 18/24, with new contacts/exits. Low-level gait interchange is not automatically safe. [Bridge study](NAV_TERRAIN_BRIDGE_V07.md).

On an independent calibration/validation/test protocol, deterministic bounded feedback around unchanged GRU+terrain gait (48 calibration runs) yields 8/12 test versus 4/12 unmodified terrain gait and 7/12 frozen gait, exits 2→0 but contacts 5→3 (still above frozen 0). Validation and test risk gates reject promotion. [Feedback study](NAV_TERRAIN_ADAPTER_V07.md).

## 4. Deliverables and priority

Two new continuation numeric checkpoints plus unchanged v0.6 fallback copy; full dynamic integration-state shards, source/configs, per-episode receipts, train curves, broader terrain/route benchmarks, and native route replay. No independent PPO training in this round: actual dynamic continuation uses 2,695 teacher-supervised updates. [Summary curves and outcomes](../evidence/terrain_summary_v07.svg).

The strongest next objective is *bounded* recovery under both force signs using teacher/reward that directly penalizes displacement, preferably a constrained dynamic-state curriculum. Then combine with robust replanning after a fall and explicit obstacle-contact safety checks; do not keep imitating unsuccessful high-displacement trajectories or substitute a narrow-course success for full navigation reliability.
