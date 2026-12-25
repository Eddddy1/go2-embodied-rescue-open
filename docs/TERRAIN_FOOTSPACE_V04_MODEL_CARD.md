# v0.4 contact-snag-aware learned Cartesian foot residual

This is a separate original simulation-only neural residual experiment motivated by the 24-case contact diagnosis, where failed stalls frequently had sustained strip nonfoot load and near-zero progress/slip. Existing frozen third-party actor and public licensed Go2 model remain mandatory. Project-generated NPZ and code Apache-2.0, third-party assets BSD-3-Clause as specified by the pinned asset lock. No private data or hardware validations; not a full gait policy, physical fall-recovery or stand-up system.

## Actual action mapping

The learned actor is an 82→64→64→12 MLP whose output is per-leg desired Cartesian foot Δx, Δy, Δz rather than motor target offsets. The action is scaled to ±3.5 cm forward, ±2 cm lateral, ±5.5 cm vertical, filtered .70/.30 and expressed in a yaw-aligned frame with world vertical. For each leg, a contact-foot geometry linear Jacobian at current simulator configuration is calculated by `mj_jac`. Restricted to that leg's three joint DOFs, the damped differential inverse map is

`delta_q = Jᵀ (J Jᵀ + λ² I)⁻¹ delta_foot`, with λ=.055,

clipped per joint to ±.10/.22/.25 rad and added to the frozen actor target. This is a local approximate kinematic correction, not exact inverse dynamics or guaranteed foot trajectory tracking. The gate scales loaded feet to .3, unloaded feet to 1.0, and when that leg has non-foot contact load >5 N the scale is at least .6. Starting contact and torque/motor limits retain the original model. No velocity-command residual is trained.

Inputs: original 45D vector, corrected local velocity (3), four foot load estimates, four tangential slip estimates, four leg-specific nonfoot force sums (snag proxy), four current foot clearance estimates inferred from downward ray against physical terrain and collision-sphere radius, twelve prior Cartesian actions, and six ahead ray heights. Actual simulation geom pose and contact data are required; no real sensor-only capability or terrain-coordinate oracle claim. Ground-relative clearance estimate may be negative when local terrain is above the foot. On a real robot, contact/clearance detection and kinematic consistency would require separate validation.

Training reward is forward progress, reference tracking, upright/side error, stronger nonfoot load penalty than the previous joint PPO, slip penalty, modest low-clearance swing penalty and action regularization, with terminal success/fall/stall penalties/bonus. PPO architecture, rollout 512, batch 128, four epochs, lr 2.5e-4, gamma .995, GAE .95 and initial zero-mean head/logstd −1.5 as earlier. Native training budget 24,576 steps: three curriculum stages of 8,192 at height scales .65/.85/1.0. Unique independent layout RNG seeds in [20M,30M) and fresh validation and test seed sets are fixed in the config before training; prior v0.4 diagnosis/learned/third-party reference tests not reused. Validation is 9 cases (3 each family), testing uses 18 fresh cases (6 each family), strict aggregate completion gain and no per-family fall/corridor increase. No checkpoint or candidate choice on test.

## Reproduction

```sh
python -m pip install -r requirements-residual.txt
python -m benchmark.fetch_assets
python -m training_public.terrain_footspace_v04 --output training_runs/terrain_footspace_v04
python -m training_public.terrain_footspace_v04 --checkpoint models/terrain_footspace_v04.npz --output training_runs/terrain_footspace_v04_replay
python -m unittest discover -s tests -p test_terrain_footspace_v04.py -v
```

NPZ numeric affine actor arrays are loaded with pickle disabled, checked for finite values and exact dimensions. Deterministic inference is compared against SB3 at export. Exact-zero foot-space residual reproduces baseline control; tests also verify the bounded/singular DLS mapping and clearance/leg-contact channels. This model is research-only unless stringent safety gate and fresh holdout both pass.

## Measured results

| Curriculum stage | Native steps cumulative | Completed train episodes | Success | Falls |
|---|---:|---:|---:|---:|
| 0 | 8,192 | 17 | 13 | 0 |
| 1 | 16,384 | 17 | 8 | 3 |
| 2 | 24,576 | 19 | 9 | 6 |

| Split / terrain | Frozen success/falls | Foot-space success/falls |
|---|---:|---:|
| validation / all | 2/9, 0 | 5/9, 2 |
| validation / fixed | 0/3, 0 | 3/3, 0 |
| validation / perturbed | 2/3, 0 | 2/3, 1 |
| validation / irregular | 0/3, 0 | 0/3, 1 |
| test / all | 2/18, 7 | 7/18, 8 |
| test / fixed | 0/6, 1 | 2/6, 3 |
| test / perturbed | 2/6, 2 | 4/6, 2 |
| test / irregular | 0/6, 4 | 1/6, 3 |

Independent validation: aggregate success improves 2→5/9, falls increase 0→2 (perturbed and irregular), so strict gate selects baseline before final evaluation. Independent test: completion 2→7/18 (+27.8 percentage points), falls 7→8, stalls 8→3, corridor departures 1→0 and mean max progress 1.882→2.481 m. Fixed terrain improves 0→2/6 but adds two falls; perturbed improves 2→4/6 with equal falls and one fewer exit; irregular improves 0→1/6 and reduces falls 4→3. This is a promising original low-level candidate for reducing stalls, but it fails validation and test no-fall-regression gates and remains experimental. No default promotion or tuning on held-out seeds.

Test-only descriptive trial means (equal weight per episode, multiple terminal statuses):

| Metric | Baseline | Foot-space |
|---|---:|---:|
| mean_foot_slip_m_s | 0.0657 | 0.0748 |
| nonfoot_contact_fraction | 0.2655 | 0.1256 |
| mean_abs_joint_residual_rad | 0.0000 | 0.0062 |
| mean_abs_vx_error_m_s | 0.4639 | 0.3807 |
| mean_clearance_m | 0.0081 | 0.0071 |
| mean_leg_nonfoot_force_n | 28.0691 | 10.1403 |

These aggregate means mix successes and failures and are not causal measures of clearance improvement. More independent terrain and explicit gait/contact safety constraints are required before promotion.

Raw train and evaluation receipt: `evidence/terrain_footspace_v04.json`, curve `evidence/terrain_footspace_v04_training_curve.csv`. Checkpoint SHA-256: `3af8188f7bbfa32b96e1c7646068da3cec29717ef9c78eed1d6a7c28bff4ecd0`.
