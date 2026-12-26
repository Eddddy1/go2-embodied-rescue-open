# Go2 v0.6 — regression diagnosis, matched locomotion ablation, and learned side-roll recovery

All experiments use the public procedural MuJoCo environments or explicitly pinned external comparator policies. No original private project data, logs, models or third-party original weights are redistributed. No hardware claim. The prior high-level navigation/support modules and frozen default gait are unchanged.

## 1. Diagnose the known fixed-course falls before combining strategies

15 exact replays of previous v0.5 receipts (status, step count, final x/y within 1e-9 m), eight additional common-state branches, **7,341 samples at 50 Hz**. In seed 5603 the original residual falls at 2.289 m vs reference stall at 2.148 m; from a shared reference state at x≥1.75 m the residual still falls at 1.979 m while the reference stalls. In seed 5365 the original decoupled guidance falls at 2.764 m, but both control arms complete after same-state switches at x≥1.75/1.95 m. Both branches are restored through the same recomputed physics-cache path. This distinguishes state/path sensitivity from a simple common failure; it does not establish causality across all terrains. Perturbed 5616 remains a separate exit failure. [Contact analysis](TERRAIN_REGRESSION_V06.md) · [measured plot](../evidence/terrain_regression_v06.svg).

## 2. Six-arm matched terrain evaluation and new PPO

Train a **252D** contact-risk MLP initialized from v0.5 residual mean, appending per-leg loaded contact, tangential slip and nonfoot force channels. New native PPO **24,576 steps**, 74 completed train episodes, 55 successes, 11 falls and 0 exits. Matched six-arm comparison uses one fresh 9-case validation and one fresh 15-case test (three terrain families); no earlier regressed seeds used for selection.

| Arm | Validation success/fall/exit (9) | Fresh test success/fall/exit (15) | Irregular test |
|---|---:|---:|---:|
| Original 45D frozen | 3/3/0 | 4/7/0 | 1/5 |
| 235D reference | 3/2/4 | 6/4/5 | 3/5 |
| v0.5 decoupled guidance alone + reference | 7/1/0 | **15/0/0** | **5/5** |
| v0.5 residual only | 8/1/0 | 8/1/4 | 3/5 |
| Actual combination of v0.5 components | 7/2/0 | 13/2/0 | 4/5 |
| New v0.6 contact-risk combined PPO | 7/1/0 | 12/2/1 | 3/5 |

The new trained candidate passes the predefined validation gate versus frozen and reference but fails the independent test due to one fixed-course exit vs frozen. The existing deterministic decoupled comparator finishes all 15 fresh runs, with no falls/exits/stalls, and meets this cohort's per-family gate. However, v0.5's independent fixed-course fall regression remains unresolved and this small cohort does not settle broader risk. The two v0.5 methods do not compose monotonically: guidance alone outperforms the combination here. No default promotion. [Model card](TERRAIN_COMBINED_V06_MODEL_CARD.md).

A second separate deterministic contact-guard calibration (72 actual runs and independent validation/test) shows the unguarded v0.5 combination 16/18 completion, zero falls/exits versus reference 12/18, 1 fall, 3 exits. The calibrated hysteretic attenuation is also 16/18 but has a fall and exit; both remain experimental because validation fails. Do not pool or rank different seed cohorts. [Guard model card](TERRAIN_CONTACT_GUARD_V06_MODEL_CARD.md).

## 3. Full side-roll posture recovery: first successful student

Prior v0.5 full-side candidates failed 0/64 across distinct test cohorts. Here a fresh same-platform test demonstrates physical simulation recovery from settled side-roll poses, using a predeclared stable-stance objective on flat and raised strip. A new independent PPO with staged pose/reward curriculum performs 32,768 native interactions and still fails 0/24. The frozen external **plain 45D Go2 recovery PPO companion** from lu-yidan/FR-Net is checked by pinned Git blob/SHA-256, safely exported to local numeric tensors, and adapted to native MuJoCo; 24/24 on the same test vs 0/24 same-PD direct stand. This is not the FR-Net paper mass-contact model or source simulator reproduction.

An independently initialized compact native BC student (45→256→128→64→12) learns from 64 successful teacher trajectories, **14,080 native action labels, 3,300 supervised updates**. Additional DAgger 7,040 labels / 2,460 updates ties the simpler BC at 16/16 validation, so BC is selected before the test. The selected own-trained student and the frozen external teacher are both **24/24** on a separate fresh side-pose cohort; direct stand with same PD is 0/24. Left/right and flat/strip each 12/12. Strict NPZ-only student replay reproduces all 24 per-case receipts exactly. Original teacher tensors not redistributed; BSD notice and model provenance included. No claim of from-scratch independent RL. [Student model card](terrain_getup_student_v06_model_card.md) · [External comparator and failed PPO](terrain_getup_v06_model_card.md) · [Native student paired demo](../assets/terrain_getup_student_v06_demo.mp4).

## 4. Recover and resume motion without physics reset

New simulation-only handoff protocol: after stable recovery, preserve physical state and switch to relative-heading 3 s forward gait (at least .5 m, no fall/exit). First fresh cohort: both teacher and student recover 16/16; both resume with original 45D gait only 4/16, showing recovery does not imply mobility. New independent same-student, same-recovered-state gait comparison:

| Gait backend | Recover | Resume gait | Flat | Raised strip |
|---|---:|---:|---:|---:|
| 45D frozen | 16/16 | 4/16 | 4/8 | 0/8 |
| 235D reference | 16/16 | **9/16** | 4/8 | **5/8** |

Neither arm falls or exits during the gait window; remaining trials fail to reach the required travel distance by the deadline. Recovery receipts equal exactly in both arms. This is separate straight gait, not waypoint navigation or hardware. [Handoff model card](TERRAIN_RECOVERY_HANDOFF_V06.md).

## Artifacts

- **57,344 actual PPO environment transitions** plus 5,760 supervised gradient updates (3,300 selected BC; 2,460 experimental DAgger), 21,120 collected native labels total.
- Separate data-regeneration tool and observation/action hashes; original fit arrays were not hashed, so exact byte equivalence to original fit arrays is not asserted. All regenerated episode receipts match the original.
- Five new numeric checkpoints (combined PPO, guard, independent recovery PPO, selected BC student, experimental DAgger) plus actual training curves, raw per-case receipts, source and replay. [Summary curves](../evidence/terrain_summary_v06.svg). Pinned rough reference download now has Git-object fallback after a raw CDN 503, with unchanged SHA-256 lock.

The strongest next experiment is direct recovery→terrain-aware gait curriculum and broader independent challenge cohorts for the decoupled reference, with actual simulated fall states rather than only posed initializations. Do not treat side-roll standing and straight gait as full rescue capability.
