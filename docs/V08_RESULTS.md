# Go2 v0.8 — displacement-constrained recovery and actual-state replanning

Continuation of v0.7 public native MuJoCo walking-fall research. Actual physical perturbations, exact captured state and continuous route experiments. No real hardware, victim detection, physical rescue or safety certification. Original private archives and upstream original checkpoint tensors remain undistributed. Existing production/default experimental gait and v06 recovery actor unchanged unless a new method qualifies all independent gates.

## 1. Native on-policy constrained recovery residual

The previous 176-attempt dynamic fall dataset exposed the .65 m final stable-stance displacement cap as a primary bottleneck. Use only v0.7 train and aggregation states plus 48 fresh eligible train states, 114 eligible total; generate separate validation and fresh frozen test cohorts. A new 65D state-conditioned 12-output bounded residual is trained around the frozen v0.6 teacher-supervised student. Explicit displacement penalties, upright/contact stability and terminal strict success. **65,536 actual PPO native interactions** in 296 stochastic episodes; none obtains strict terminal recovery. All four deterministic checkpoints achieve 10/22 strict validation, identical to v06 (all −Y fail), so no promotion. Lowest-displacement diagnostic checkpoint at 16,384 transitions evaluated independently.

| Fresh 38 eligible / 40 attempts | Strict success | −Y /20 | +Y /18 | Upright | Mean final shift |
|---|---:|---:|---:|---:|---:|
| Same-PD direct | 5 | 0 | 5 | 13 | .673 m |
| v06 student | 16 | 0 | 16 | 36 | .672 m |
| v07 BC continuation (unselected) | 18 | 1 | 17 | 36 | .624 m |
| v07 DAgger continuation (unselected) | 18 | 1 | 17 | 36 | .623 m |
| v08 residual diagnostic | 17 | 0 | 17 | 36 | .664 m |

Test gate alone passes vs prior, validation fails, still no improvement for negative perturbation. Retain failure evidence and four numeric checkpoint snapshots. Separate training-fitted episode-static mirror diagnostic also fails: fresh teacher16/36 vs selector13/36 (right-direction16→12), not promoted. [Residual + reflection card](terrain_dynamic_residual_v08_model_card.md).

### 1b. Two-stage recenter and final stable-stance integration

A separate deterministic composition, not PPO improvement: use original recovery prior to regain upright stance, apply a short bounded gait command toward the captured fall origin, then transition to a ramped direct standing PD target to allow sustained loaded stance before the original 4.4s deadline. The first recenter version reduced final negative-direction displacement but could not hold three loaded feet for a final continuous second; strict success did not improve. Refined standing finish was selected on training only, with independently generated validation and fresh held-out states. Fixed parameters: recenter goal .43 m, speed .55 m/s, trigger .57 m, latest start 100 / latest stop 140 control updates.

| Independent dynamic-fall split | Unchanged prior | Refined recenter | Negative-Y | Positive-Y |
|---|---:|---:|---:|---:|
| validation (23 eligible) | 11/23 | **21/23** | 0→10/12 | 11→11/11 |
| fresh test (39 eligible) | 19/39 | **28/39** | 0→9/20 | 19→19/19 |

Both per-direction/terrain strict gates pass in these cohorts. Test mean final negative-direction displacement .917→.673 m, overall .689→.564 m; both arms 39/39 upright. Flat 10→15/20, strip 9→13/19. This is a significant improvement in **final** bounded recovery, not a guarantee of peak excursion below .65 m; all 20 negative-direction fresh test trials still exceed .65 m at peak (mean peak .9778 m, unchanged), including the nine subsequently successful stance attempts. The post-upright recenter returns toward the origin after an overshoot. Pathwise safety remains unresolved. No real hardware/safety claim. Treat as a qualified isolated recovery composition; the original global route/default is unchanged until independently verified. [Recenter model card](terrain_dynamic_recenter_v08_model_card.md).

## 2. Actual recovered-state route reanchoring

Four preregistered local replan/alignment/watchdog candidates over eight development cases; none strictly improves completion with risk nonregression. Best research candidate fixes line anchor to current recovered XY, aligns heading with bounded motion and gradually resumes the same outstanding waypoint. No reset of qpos/qvel/time or waypoint acceptance. Separate validation and untouched test use exactly paired native disturbances and pre-handoff event prefixes.

| Split | v0.7 complete / falls / exits | Replan complete / falls / exits |
|---|---:|---:|
| Development (8) | 5 / 9 / 1 | 4 / 9 / 0 |
| Validation (8) | 2 / 10 / 2 | **6 / 9 / 0** |
| Fresh test (12) | 4 / 15 / 1 | **6 / 14 / 0** |

Test irregular courses 1→3/6 completion; stalls 4→3, recovery failures 3 each. Test gate passes, but validation fixed-family falls 4→5 and dev gate fails. No default promotion. **80 actual native rollouts**, exact pre-first-handoff prefix on all 20 independent paired trials. See selected seed 8302 video: v07 stalls, v08 completes. [Full route study](TERRAIN_ROUTE_REPLAN_V08_MODEL_CARD.md), [native replay](../assets/terrain_route_replan_v08_demo.mp4).

## 2b. Live composition on an independent continuous route cohort

Combine the refined recenter controller with selected v0.8 reanchor on eight new paired physical routes; compare exactly the same v08 reanchor+v06 recovery. The recenter uses the route's actual live MjData, group5 ground-ray geometry, tracks each real 20 ms control update, checks corridor/x bounds and total time at every update, and retains the original route-origin continuous stable-stance requirement. No pause/teleport/reset to fake recovery. Strict route checks can terminate before isolated controller completion.

| Fresh eight-route test | Complete | Falls | Stable recoveries | Exits | Recovery failures | Stalls |
|---|---:|---:|---:|---:|---:|---:|---:|
| v0.8 replan + v06 | 4/8 | 9 | 5 | 2 | 2 | 0 |
| v0.8 replan + refined recenter | 3/8 | 8 | 5 | 2 | 2 | 1 |

Fresh actual route test **does not improve integrated route success**. Three irregular successes retained; fixed seed8401 complete→stall. The isolated terminal gate improvement is not evidence that route behavior improves. No global default promotion. Two complete evaluations reproduce exact event outcomes, final pose/time/receipts. Peak post-settle route recovery displacement per case logged (maximum .818 m). Exact matched pre-recovery event prefixes and continuous physics guards; see [live experiment](TERRAIN_ROUTE_LIVE_RECENTER_V08.md).

## 3. Terrain-aware high-level GRU adaptation

Actual terrain-gait teacher collects 24 new native train trajectories (2,531 10 Hz labels), 16 separate held-out validation trajectories (1,852 labels), and another 16 on-policy teacher/student mixed trajectories (1,802 labels). Warm-start v0.3 GRU and rehearse only previous training samples. **1,000 BC and 600 DAgger optimizer updates**, no new PPO in this arm. New launch proxy deliberately offsets/rotates the standing robot; it is not the captured state after an actual physical fall. Same 235D gait and feedback across all arm inference, ideal integrated odometry, measured rays, no oracle layout as high-level model input.

| High-level actor | Validation reaches /16 | Fresh test reaches /24 | Falls | Contacts | Bounds exits |
|---|---:|---:|---:|---:|---:|
| Existing v0.3 GRU | 14 | 18 | 2 | 4 | 0 |
| Native BC adaptation | 13 | **21** | **1** | 2 | 0 |
| DAgger adaptation | 12 | 18 | 4 | 1 | 0 |
| Reactive teacher | 15 (collection) | 19 | 3 | 1 | 0 |

BC improves fresh off-center/yaw launches 6→9/12; nominal 12/12 unchanged. DAgger off-center 10/12 but nominal 8/12. Neither qualifies strict validation, so retain old model despite BC test improvement. All 14 numeric shards and original per-shard hashes published. [Training/model card](NAV_TERRAIN_TRAIN_V08_MODEL_CARD.md).

Separate independent 48 native route local-range swept-footprint guard experiment: goal completion19/24→19/24, falls5→4, but introduces one obstacle contact (baseline 0). Guard fails to improve aggregate completion and not strictly safe. [Range guard](NAV_RANGE_GUARD_V08.md).


## Deliverables and next objective

Eight new native state shards (280 attempted captures, 268 eligible) and full receipts, 65,536 actual PPO steps, 1,600 actual high-level supervised updates, 4,333 new navigation fit labels plus 1,852 held-out labels, all numeric high-level and residual experimental weights, 14 native trajectory shards, selected exact visual route replay. [Measured summary](../evidence/terrain_summary_v08.svg).

**Qualified only within isolated terminal-bounded recovery:** recenter + direct standing finish. All global locomotion/route defaults remain unchanged, because full-route overall success is not reproduced by the live composition. Next work must constrain peak outward displacement during the initial roll and recovery (not just return), preserve stable foot loading, then integrate true route replanning in an obstacle-aware local corridor. Do not simply raise PPO iteration counts or promote based on a one-off test gain.
