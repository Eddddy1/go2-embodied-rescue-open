# v0.8 terminal-bounded dynamic recovery: recenter + ramped loaded stance

**Selected engineering composition passed independent simulated terminal recovery gates; not a successful new PPO checkpoint, not pathwise safety.** Actual v0.8 65,536-step residual PPO and static mirror selector failed validation; see separate cards and preserved results. This composition uses existing v06 BC recovery prior and pinned frozen native gait, no additional learned checkpoint. Parameters selected only using fresh v08 train cohort.

## Native controller and protocol

Start from captured actual walking-fall integration state as in v07/v08. Continue source-aligned BC until measured upright >.93, height .23–.44m, ≥3 loaded feet, speed <.40 and angular speed <.8 for three consecutive controls. If shift exceeds trigger .57m and before start cutoff, switch to frozen gait: body-frame displacement-to-origin command, clipped vector norm, blend current target into gait over eight controls. Origin is captured post-settle fall state; simulated odometry and local ground ray assumed. One recenter attempt stops when displacement reaches goal, cutoff, or upright falls below .65. Every arm retains 220×20ms=4.4s horizon, >.94 upright, .24–.43m measured height, speed<.18m/s, angular speed<.4rad/s, ≥3 loaded feet and terminal contiguous ≥1s stable pose with **final** displacement <.65m. Peak measured independently. Baseline v06 recovery-only controller on exact same captured state. No physical reset/teleport/pose assignment between stages.

First grid goal .35/.43/.50, speed .35/.55, trigger .57, latest start120, stop150 resumes source BC after gait. Selected diagnostic .35/.55 with best displacement tie, strict training21/48 vs21/48. Independent validation81040–81051/test81060–81079: validation12/24 vs12/24, test17/38 vs17/38, both failed aggregate improvement. Test negative-Y final mean shift .951→.654m; 11/20 below .65m final vs0/20 baseline, but **0/20** have ≥3 terminal loaded feet and none meet 1s stable. Peak mean1.025m unchanged, all20 exceed .65. Finish transition failed.

## Separate refined finish

After train-only diagnosis, separate grid uses direct DEFAULT joint standing PD30/.8, ramped for eight controls from actual end-gait posture. Same physical MjData and velocities preserved. Grid goal .43/.50, speed .55, latest start100, latest stop120/140, trigger .57. Selected on train only: goal **.43m**, speed **.55m/s**, start **100**, stop **140**, finish_direct true. Train strict34/48 vs21/48, negative-Y13/24 vs0, positive-Y21/24 unchanged, flat17/24 vs12, strip17/24 vs9. No modification based on independent results. New validation81140–81151 (23/24 eligible), test81160–81179 (39/40 eligible), disjoint from all previous groups. Full actual captured states/manifest hashes included.

| Independent | Baseline v06 | Refined composition |
|---|---:|---:|
| Validation strict | 11/23 | 21/23 |
| Validation −Y | 0/12 | 10/12 |
| Validation +Y | 11/11 | 11/11 |
| Validation flat / strip | 5/11, 6/12 | 10/11, 11/12 |
| Fresh test strict | 19/39 | 28/39 |
| Fresh test −Y | 0/20 | 9/20 |
| Fresh test +Y | 19/19 | 19/19 |
| Fresh test flat / strip | 10/20, 9/19 | 15/20, 13/19 |
| Fresh test upright | 39/39 | 39/39 |
| Fresh test final mean shift | .689m | .564m |

Strict final gate +9/39 (+23.08 pp) with no directional or terrain family regression, both gate passes. This is a **native engineered controller sequence**, not learned residual PPO improvement, no real deployment assertion.

### Pathwise failure explicitly retained

Negative-Y fresh test mean final shift .9169→.6728m; mean peak .9778m unchanged, **all20/20** negative-Y trials exceed .65m at some point. **All nine** successful negative-Y cases exceeded .65m earlier then returned within cap at terminal stable stance. Validation similarly all12 negative-Y exceed peak .65, mean .9628m; ten terminal successes. Thus terminal recovery target improves but **never exceeding .65m is NOT solved**. In confined obstacles peak excursion can be unacceptable. Final ≥3 loaded feet in 18/20 negative-Y, terminal stable≥1s improves0→9/20, showing direct finish addresses prior stance failure. No real odometry/floor sensor, collision envelope, continuous route or real robot validation in this isolated protocol.

## Reproduction and live integration

Run module training_public.terrain_dynamic_recenter_v08 modes select, generate_validation, validate, generate_test, test in sequence, all with --data training_runs/dynamic_v08 --fresh training_runs/recenter_v08 --output training_runs/recenter_v08_run. For refined experiment run training_public.terrain_dynamic_recenter_stand_v08 with same modes, original training data, separate output/fresh directories. Parameter receipt configs/terrain_dynamic_recenter_stand_v08.json. Full train grid, validation/test including peak shift, stance contacts and event timings in evidence/terrain_dynamic_recenter*.json; actual state shards in evidence/dynamic_fall_v08_data. Additional live interface trial(m,state,prior,gait,param,live_rig=rig) requires exact matching full integration state, existing native Rig/MjData, v06 BC actor, native frozen gait and fixed selected params. With pre-existing Rig no restore/reinitialization occurs and existing data advances continuously. Tests check exact live vs branch receipt and native time. Source Apache-2.0, upstream teacher-dependent prior attribution as v06, no external tensors distributed.
