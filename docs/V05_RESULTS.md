# Go2 v0.5 — risk-aware terrain tracking and posture recovery

All experiments use the public generated MuJoCo environments, pinned external policies where indicated, and newly produced project-owned weights/parameters. The v0.3 high-level navigation and support pipeline and frozen default are unchanged. No real robot results.

## 1. Risk-aware terrain tracking, learned joint corrections

The previous full-actor transfer traded falls for corridor exits. This experiment instead freezes the measured 235D terrain actor and trains a bounded 12-output neural joint residual. The 240D observation adds cross-track, heading, lateral velocity and integral state; reward targets lateral/yaw tracking, corridor risk and native contact force/slip. **24,576 PPO transitions**, 73 completed exploratory episodes and 49 successes; final numeric checkpoint evaluated on a separate validation cohort and an untouched test cohort.

| Paired 18-case test | Completion | Falls | Corridor exits | Irregular completion |
|---|---:|---:|---:|---:|
| 45D frozen | 6/18 | 7 | 0 | 2/6 |
| 235D measured terrain reference | 10/18 | 3 | 3 | 2/6 |
| Learned joint residual | **15/18** | **1** | **1** | **5/6** |

Mean absolute cross-track under the 235D reference decreases .1720→.1226 m (28.7% reduction), yaw error .1900→.1386 rad (27.1% reduction). Both independent gates fail: irregular validation falls increase 1→2 against reference; fixed test falls 0→1 against reference and perturbed test exits 0→1. Keep research checkpoint, not default. [Detailed model card](TERRAIN_YAW_V05_MODEL_CARD.md) · [raw evidence](../evidence/terrain_yaw_v05.json).

## 2. Decoupled yaw / lateral guidance (no actor weight changes)

A separate matched experiment isolates deterministic guidance rather than changing locomotion weights. Calibrate 12 predeclared command coefficient vectors across 108 actual native runs; compare top 3 on independent validation and choose before the untouched test. The selected controller passed validation against both baseline and measured reference with 11/12 completion and zero falls/exits (versus 3/12 and 8/12 respectively).

| Different paired 18-case test | Completion | Falls | Corridor exits | Irregular completion |
|---|---:|---:|---:|---:|
| 45D frozen | 6/18 | 3 | 0 | 2/6 |
| 235D measured terrain reference | 12/18 | 0 | 3 | 2/6 |
| Decoupled guidance | **14/18** | **1** | **0** | **4/6** |

The new guidance eliminates reference exits on this sample and improves aggregate completion, but introduces a fixed-course fall. The test gate rejects promotion. Do not pool or directly rank these results with Section 1; different seeds and experiments. [Model card](TERRAIN_GUIDANCE_V05_MODEL_CARD.md) · [Raw receipts](../evidence/terrain_guidance_v05.json) · [Selected paired replay](../assets/terrain_guidance_v05_demo.mp4).

## 3. Can the robot recover after side roll?

A new native, separate pose-recovery benchmark uses settled crouched and full ±side-roll initializations over flat and raised-strip support. The robot must maintain a stable loaded 3-foot stance with pose/velocity/displacement bounds for the final 1 s. No resets during each rollout. The two CEM experiments actually execute **1,424 optimizer training trajectories**; a further closed-loop proprioceptive PPO executes **24,576 native transitions**. These are not locomotion traversals.

| Method | Candidate crouch test | Candidate full-side test | Candidate vs matched direct stand |
|---|---:|---:|---:|
| Two keyframes CEM | 10/12 | 0/24 | 10/36 = 10/36 |
| Three faster keyframes CEM | 9/12 | 0/24 | 9/36 = 9/36 |
| Closed-loop 48D PPO | 6/8 | 0/16 | 6/24 = 6/24 |

All three validation gates fail. Across separate cohorts, 64 full-side candidate trials have zero stable recoveries, and the fast sequence often rolls onto the back; short-horizon PPO improves posture slightly, not recovery. No locomotion handoff or physical stand-up validation. Preserve full negative evidence. [Recovery model card](TERRAIN_GETUP_V05_MODEL_CARD.md).

## Artifacts and next steps

**49,152 actual native PPO transitions** across the tracking and recovery policies, plus 1,424 CEM recovery search rollouts and 108 command calibration rollouts; all additional validation and test rollouts reported separately. Five new numeric checkpoints (two neural policies, two pose-trajectory vectors, one command-coefficient vector), test receipts, scripts, and [training curves](../evidence/terrain_v05_learning_curves.svg).

The strongest next research direction is to combine the lateral command insight with a constrained learned correction **only in a new predeclared experiment**; neither candidate has passed the full gate and combining them is untested. Improve fixed-terrain fall resistance and perturbation exits with a staged contact-aware curriculum. Recovery requires longer staged roll/tuck/stand training and true fall-state initialization. No safety certification or real rescue capability.
