# Model card — v0.31 joint state and response identification (experimental)

The two head checkpoints are `models/terrain_joint_world_joint_v31.npz` (predeclared primary) and `models/terrain_joint_world_no_anchor_v31.npz` (matched ablation). The original v25 structured base and v28 warm-start checkpoint are version-pinned repository dependencies; they are not replaced. All weights are numeric NPZ, loaded with pickle disabled. Neither head is a controller.

## Intended use

Research-only, known-action MuJoCo forward prediction for Go2's generated search/rescue terrain. Inputs are measured 63D state, known 12D absolute joint target and 7D simulator domain information (friction/mass/strip scale and geometry). The model maps to next 63D state and inherited v25 risk score; risk score itself is not newly calibrated. This assumes exact simulator-derived state and known domain information; there is no hardware-ready estimator or sensor-only guarantee.

The frozen v25 model includes a fitted PD-velocity prior, bounded residuals, and trapezoidal position and quaternion integration. The v28-compatible head sees normalized state/action/condition, current target error and current observed load. Both v31 arms use identical initialization and cap the root linear velocity correction at 25% of the old v28 cap (0.01375 m/s per component per control); angular/joint/foot residual caps are unchanged. They preserve ordered AABB coordinates and nonnegative log load/slip/snag channels. The primary adds supervised absolute xy endpoint loss and v25 xy anchor loss at 1, 4 and 8 controls; no-anchor excludes that term. Both train on measured 8-step state sequences and paired target-response loss.

## Training and evaluation boundaries

Only original v24 training episodes and v28 training episodes and paired branches are used. No v24 validation/test, v25/v28 heldout, or v30 native outcomes are used as training. Both arms have 480 fixed AdamW updates, same random seed, learning rate, state windows and balanced paired draws. The primary was specified before any new test data, and neither candidate is selected or tuned by the new heldout results.

The independent native test comprises seed block 31200/31201, 31220/31221, 31240/31241, 31260/31261 and 31280/31281, with two frozen course arms per seed. Fresh +/-0.04 rad perturbations use exact carried integration snapshot restores, actual target clipping and torque-speed saturation, native contacts/steps, and the same predeclared selection by measured initial load and unperturbed baseline contact-transition status used in v28.

## Gate and limitations

The primary must preserve every 1/4/8-step xy/joint/orientation error metric within 5% of the fresh v25 comparator and no worse than v24 or CV, beat both v24 and v25 paired joint-response MAE in all initial loaded/low-load 4/8-step bins, attain sign accuracy >=0.65, and have numerically valid native courses and zero pair-branch numeric/contact/body-exit/fall stops. Report stable/contact-transition-stratified results separately, not as independent corroboration. No post-test threshold relaxation.

**Result:** both heads pass all three predeclared offline gates on the independent 20-course / 240-pair cohort. The joint head reduces 8-control xy MAE to 0.00348372 m (v25 0.00378504, v28 0.00402071), improving prior state retention while preserving pair-response improvements against v24/v25; not every metric or response bin improves over v28/no-anchor. All 480 native paired branches complete without guard stops. The 20 data-generating courses include 3 falls, 9 body exits and 3 contacts; these are not learned-model control outcomes. See [V31_RESULTS.md](V31_RESULTS.md) for exact results and frozen archive details. This is offline forward-model identification, not uncertainty-certified model predictive control, BPTT actor training, autonomous route completion or physical-robot safety evidence. Correlated windows/branches are not independent robot trials. Higher-frequency control, out-of-distribution scenes, hardware sensors and sim-to-real transfer are unverified. No default policy promotion.
