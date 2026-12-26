# Project-generated v0.1 checkpoints

All files below are numeric NPZ tensors, Apache-2.0, newly trained from public procedural simulations; no upstream actor tensors or original private checkpoints are bundled. Follow the associated model card for command lines, configurations, evaluation and limitations.

| Download | Model card / status |
|---|---|
| [nav_v01.npz](nav_v01.npz) | [Goal-conditioned GRU](../docs/NAV_V01_MODEL_CARD.md); hybrid recommended for simulation only |
| [nav_dagger_v01.npz](nav_dagger_v01.npz) | [DAgger correction](../docs/NAV_DAGGER_V01_MODEL_CARD.md); raw failed |
| [native_gru_v01.npz](native_gru_v01.npz) | [Original sensor GRU](../docs/NATIVE_GRU_V01_MODEL_CARD.md); offline |
| [support_v01_weights.npz](support_v01_weights.npz) | [Support perception](../docs/support_v01_model_card.md); calibrated low recall |
| [support_v01_candidate_weights.npz](support_v01_candidate_weights.npz) | [Candidate ablation](../docs/support_v01_candidate_model_card.md); fails false-accept target |
| [terrain_residual_ppo_v01.npz](terrain_residual_ppo_v01.npz) | [Residual PPO](../docs/TERRAIN_RESIDUAL_MODEL_CARD.md); experimental failed progression |
| [terrain_search_v01.npz](terrain_search_v01.npz) | [Structured residual search](../docs/TERRAIN_RESIDUAL_MODEL_CARD.md); legacy frame |
| [terrain_corrected_v01.npz](terrain_corrected_v01.npz) | [Corrected-frame structured residual](../docs/TERRAIN_CORRECTED_MODEL_CARD.md); no mixed-course gain |

The upstream Go2 model and frozen PPO are obtained using `python -m benchmark.fetch_assets`, subject to their own license.

## v0.2 checkpoints

| Download | Model card / status |
|---|---|
| [nav_v02_bc.npz](nav_v02_bc.npz) | [Direct-command GRU](../docs/NAV_V02_MODEL_CARD.md), 17/18 nominal and 6/6 stress simulation |
| [nav_v02_dagger.npz](nav_v02_dagger.npz) | [Direct GRU with correction](../docs/NAV_V02_MODEL_CARD.md), 17/18 nominal and 6/6 stress simulation |
| [support_v02_depth_weights.npz](support_v02_depth_weights.npz) | [Near-ground depth + horizontal LiDAR](../docs/support_v02_model_card.md), nominal target met but stress fails |
| [support_v02_lidar_weights.npz](support_v02_lidar_weights.npz) | [Horizontal-only ablation](../docs/support_v02_model_card.md) |
| [terrain_v02.npz](terrain_v02.npz) | [Measured ray terrain residual](../docs/TERRAIN_V02_MODEL_CARD.md), no observed holdout benefit |
| [terrain_recovery_v02.npz](terrain_recovery_v02.npz) | [Pause/restart experiment](../docs/TERRAIN_RECOVERY_V02_MODEL_CARD.md), regressed on held-out tests |
| [support_v02_robust_weights.npz](support_v02_robust_weights.npz) | [Noise-augmented regularized support](../docs/support_v02_robust_model_card.md), improved recall; stress threshold failure |
| [terrain_feedforward_v02.npz](terrain_feedforward_v02.npz) | [Anticipatory measured-height speed adjustment](../docs/TERRAIN_FEEDFORWARD_V02_MODEL_CARD.md), mixed completion +18.75pp but falls increase |

## v0.3 checkpoints

| Download | Model card / status |
|---|---|
| [nav_v03_bc.npz](nav_v03_bc.npz) | [Rotated/new-layout direct GRU](../docs/NAV_V03_MODEL_CARD.md), 24/24 nominal, 8/8 range-noise stress |
| [nav_v03_dagger.npz](nav_v03_dagger.npz) | [New-layout direct correction](../docs/NAV_V03_MODEL_CARD.md), 24/24 nominal, 8/8 range-noise stress |
| [support_v03_weights.npz](support_v03_weights.npz) | [Attitude/occlusion-aware measured gate](../docs/support_v03_model_card.md), fails stress target |
| [terrain_v03.npz](terrain_v03.npz) | [Risk-constrained terrain calibration](../docs/TERRAIN_V03_MODEL_CARD.md), exact zero fallback selected |
| [terrain_smallguard_v03.npz](terrain_smallguard_v03.npz) | [Tiny speed residual](../docs/TERRAIN_SMALLGUARD_V03_MODEL_CARD.md), validation passes but held-out fails |
| [support_v03_dual_weights.npz](support_v03_dual_weights.npz) | [Dual-view depth and redundant reference](../docs/support_v03_dual_model_card.md), aggregate stress risk target met but worst scene/interval/recall caveats |

## v0.4 terrain checkpoints (all experimental)

| Download | Model card / status |
|---|---|
| [terrain_joint_proprio_v04.npz](terrain_joint_proprio_v04.npz) | [Contact/proprio joint PPO](../docs/TERRAIN_JOINT_PPO_V04_MODEL_CARD.md), matched-budget no aggregate improvement |
| [terrain_joint_ray_v04.npz](terrain_joint_ray_v04.npz) | [Ray/contact joint PPO](../docs/TERRAIN_JOINT_PPO_V04_MODEL_CARD.md), generalized result regressed |
| [terrain_footspace_v04.npz](terrain_footspace_v04.npz) | [Cartesian foot-space PPO](../docs/TERRAIN_FOOTSPACE_V04_MODEL_CARD.md), reduced snag and stalls, fell safety gate |
| [terrain_distill_bc_v04.npz](terrain_distill_bc_v04.npz) | [Direct student BC](../docs/TERRAIN_DISTILL_V04_MODEL_CARD.md), teacher-derived targets, failed |
| [terrain_distill_dagger_v04.npz](terrain_distill_dagger_v04.npz) | [Direct student correction](../docs/TERRAIN_DISTILL_V04_MODEL_CARD.md), failed |
| [terrain_transfer_ppo_v04.npz](terrain_transfer_ppo_v04.npz) | [Direct full-actor PPO transfer](../docs/TERRAIN_TRANSFER_PPO_V04_MODEL_CARD.md), derivative initialized from attributed reference, exit regression |

The 235D external teacher remains separately fetched under the new asset lock, not a downloadable project-trained checkpoint.


## v0.5 checkpoints — all experimental, frozen default retained

| Download | Model card / status |
|---|---|
| [terrain_yaw_v05.npz](terrain_yaw_v05.npz) | [Bounded learned joint residual](../docs/TERRAIN_YAW_V05_MODEL_CARD.md), 15/18 test; strict risk gate fails |
| [terrain_guidance_v05.npz](terrain_guidance_v05.npz) | [Seven command coefficients](../docs/TERRAIN_GUIDANCE_V05_MODEL_CARD.md), 14/18; independent fixed-course fall regression |
| [terrain_getup_v05.npz](terrain_getup_v05.npz) | [Two-keyframe CEM](../docs/TERRAIN_GETUP_V05_MODEL_CARD.md), full side 0/24 |
| [terrain_getup_dynamic_v05.npz](terrain_getup_dynamic_v05.npz) | [Three-keyframe CEM](../docs/TERRAIN_GETUP_V05_MODEL_CARD.md), full side 0/24 |
| [terrain_getup_ppo_v05.npz](terrain_getup_ppo_v05.npz) | [Proprioceptive PPO](../docs/TERRAIN_GETUP_V05_MODEL_CARD.md), full side 0/16 |

The first two require the separately fetched attributed terrain-scan reference; neither contains its tensors. All five numerical checkpoints were generated from the public simulator, not private inputs.


## v0.6 checkpoints

| Download | Model card / status |
|---|---|
| [terrain_combined_v06.npz](terrain_combined_v06.npz) | [New contact-risk combined PPO](../docs/TERRAIN_COMBINED_V06_MODEL_CARD.md), 12/15 test, strict risk gate fails |
| [terrain_contact_guard_v06.npz](terrain_contact_guard_v06.npz) | [Deterministic contact attenuation](../docs/TERRAIN_CONTACT_GUARD_V06_MODEL_CARD.md), 16/18 test, validation and test gate fail |
| [terrain_getup_curriculum_v06.npz](terrain_getup_curriculum_v06.npz) | [Independent staged PPO](../docs/terrain_getup_v06_model_card.md), side recovery 0/24 |
| [terrain_getup_student_v06.npz](terrain_getup_student_v06.npz) | [Selected native BC recovery student](../docs/terrain_getup_student_v06_model_card.md), 24/24 on new full-side simulated poses |
| [terrain_getup_student_dagger_v06.npz](terrain_getup_student_dagger_v06.npz) | [Unselected experimental DAgger student](../docs/terrain_getup_student_v06_model_card.md), 16/16 validation tie |

External reference weights are separately fetched, never bundled. Teacher-supervised student is independently initialized and trained on generated labels, with upstream BSD attribution and license caveat.


## v0.7 checkpoints

| Download | Model card / status |
|---|---|
| [terrain_dynamic_bc_v07.npz](terrain_dynamic_bc_v07.npz) | [Native dynamic-fall BC continuation](../docs/terrain_dynamic_recovery_v07_model_card.md), strict 18/39, not promoted |
| [terrain_dynamic_dagger_v07.npz](terrain_dynamic_dagger_v07.npz) | [Native on-policy relabel continuation](../docs/terrain_dynamic_recovery_v07_model_card.md), strict 18/39, not promoted |
| [terrain_dynamic_recovery_v07.npz](terrain_dynamic_recovery_v07.npz) | Selected fallback, **identical bytes to v0.6 BC**; not a newly promoted trained policy |

All dynamic states are generated from public native simulation. No original teacher tensor bytes distributed.


## v0.8 checkpoints — research candidates, prior global default retained

| Download | Model card / status |
|---|---|
| [terrain_dynamic_residual_v08.npz](terrain_dynamic_residual_v08.npz) | [Bounded residual diagnostic](../docs/terrain_dynamic_residual_v08_model_card.md), 16,384 step snapshot, strict validation failed |
| [step 16,384](terrain_dynamic_residual_v08_step_16384.npz), [32,768](terrain_dynamic_residual_v08_step_32768.npz), [49,152](terrain_dynamic_residual_v08_step_49152.npz), [65,536](terrain_dynamic_residual_v08_step_65536.npz) | Complete native PPO research snapshots, no promotion |
| [nav_terrain_bc_v08.npz](nav_terrain_bc_v08.npz) | [Terrain-gait high-level BC adaptation](../docs/NAV_TERRAIN_TRAIN_V08_MODEL_CARD.md), 21/24 fresh test, validation failed |
| [nav_terrain_dagger_v08.npz](nav_terrain_dagger_v08.npz) | [Terrain-gait DAgger adaptation](../docs/NAV_TERRAIN_TRAIN_V08_MODEL_CARD.md), validation failed |

The qualified isolated terminal recenter controller is a **deterministic composition** around the unchanged v06 prior plus frozen gait and direct stance, not a new trained checkpoint. See [controller config](../configs/terrain_dynamic_recenter_stand_v08.json). Actual live route combination does not pass overall route criteria. No original external tensors are included.

## v0.9 peak recovery search
[Six numeric CEM parameters](terrain_peak_recovery_v09_candidate.npz) selected the exact no-change vector. This is not a new trained neural actor. Both validation and test peak gates fail; [full result](../docs/V09_RESULTS.md).

## v0.10 — research candidates
- [terrain_envelope_v10.npz](terrain_envelope_v10.npz): 58D proprioception/ray and native-geometry short-horizon envelope MLP, 1,200 train-only optimizer updates; nominal calibrated admission improves, shifted gates fail. [Model card](../docs/TERRAIN_ENVELOPE_V10_MODEL_CARD.md).
- [terrain_peak_phase_v10.npz](terrain_peak_phase_v10.npz) and [terrain_peak_priority_v10.npz](terrain_peak_priority_v10.npz): new 14D numeric CEM parameter candidates, not neural weights, neither promoted. [Model card](../docs/terrain_peak_phase_v10_model_card.md).

## v0.11 native command response MLP
[terrain_motion_model_v11.npz](terrain_motion_model_v11.npz) — native short-horizon dynamics predictor, 1,800 train-only updates; learned turn-only isolated gates pass, obstacle route fails. [Model card](../docs/TERRAIN_MOTION_MODEL_V11.md). Separately searched actuator-only braking parameters are [capture-point config](../configs/terrain_contact_brake_v11.json) and [early torque config](../configs/terrain_contact_torque_brake_v11.json), engineering controller candidates, no neural weights or promotion.

## v0.12 candidates
- [terrain_arrival_student_v12.npz](terrain_arrival_student_v12.npz) — imitation command selector, 1,500 updates, strict gates failed; restricted predictive teacher (uses frozen v11 response model) passed isolated gates. [Card](../docs/TERRAIN_ARRIVAL_V12.md).
- [Short selected/BC/DAgger](terrain_learned_contact_brake_v12.npz) and [long selected/BC/DAgger](terrain_learned_contact_long_v12.npz) — 57D native contact brake action classifiers; separate checkpoints and action configs, both strict peak gates fail. [Short card](../docs/terrain_learned_contact_brake_v12_model_card.md), [long card](../docs/terrain_learned_contact_long_v12_model_card.md).

## v0.13 candidates
[terrain_second_gap_student_v13.npz](terrain_second_gap_student_v13.npz): bounded command-class learner, 480 labels and 1,000 updates; no second-gap success. [Card](../docs/TERRAIN_SECOND_GAP_V13.md). [terrain_trigger_support_v13.npz](terrain_trigger_support_v13.npz): initial trigger-time mode classifier, 48 train-only labels/450 updates; trigger-origin test improves, validation fails. [Card](../docs/terrain_trigger_support_v13.md). Neither is promoted.
