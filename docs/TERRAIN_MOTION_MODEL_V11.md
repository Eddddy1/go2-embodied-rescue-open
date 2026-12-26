# v0.11 native short-horizon motion dynamics and turn-only adaptation

Simulation-only research candidate around the unchanged pinned 235D gait. It learns **command response**, not a new joint-level locomotion actor. The 0.2s model uses 55D proprioception, command, local measured velocity, root height and six ground rays; 96/64 MLP hidden layers, Smooth L1 loss with train-only normalization, AdamW, 1,800 supervised updates. Predicts local frame XY delta, yaw change, final local planar velocity, terminal angular rate and window minimum upright. Uses ideal simulator motion state, no hardware or safety claim.

76 disjoint native response episodes, 1,064 labeled nonoverlapping 0.2s windows (560 train, 224 validation, 280 test). 125,400 actual 2ms physics substeps including warmup. Baseline simple nominal command integration.

| Held-out response split | Kinematic endpoint mean error | Learned |
|---|---:|---:|
| Validation | 4.216 cm | 0.779 cm |
| Test | 4.121 cm | 0.810 cm |

Test yaw delta absolute error .0365→.00861 rad, terminal velocity X .1105→.0418 m/s, Y .0935→.0415 m/s, angular rate .1810→.0731 rad/s. Better response prediction is not a trajectory guarantee.

## Original primitive candidate evaluation
A finite action lattice around analytic target velocity selects a command by predicted short-horizon motion/speed and upright penalty, with two fixed trust penalties. Selection on 12 fresh validation cases, final evaluation on 24 fresh heldout cases, balanced straight, turn, brake. Nominal straight target .9m, isolated turn ±.70rad, brake from a walking warmup; final criteria include low speed, yaw error, travel limits, continuous stable updates. 20ms sampled trajectory, not continuous-time safety. All three use identical actual native physics.

| Arm | Validation all | Test all | Test straight | Test turn | Test brake | Test falls |
|---|---:|---:|---:|---:|---:|---:|
| Analytic | 10/12 | 20/24 | 8/8 | 4/8 | 8/8 | 0 |
| Selected predictive | 12/12 | 22/24 | 6/8 | 8/8 | 8/8 | 0 |

Candidate passes validation, fails independent test because straight regresses. Does not promote all-task command adaptation.

## Turn-only hypothesis on new cohorts
After discovering regression, freeze the learned selector to apply only during turn; use exactly unchanged analytic straight/brake. Test the hypothesis on fully independent new seed cohorts (12400–12411 and 12500–12523), not the original test. Both validation and test pass predeclared isolated gate.

| Arm | Validation all | Test all | Test straight | Test turn | Test brake | Test falls |
|---|---:|---:|---:|---:|---:|---:|
| Analytic | 10/12 | 19/24 | 7/8 | 4/8 | 8/8 | 1 |
| Turn-only | 12/12 | 23/24 | 7/8 | 8/8 | 8/8 | 1 |

Nonturn native trace digests are exactly identical across paired arms; that includes the existing straight fall. Mean final yaw error on turn improves .162→.081 rad. This qualifies an **isolated simulation turn skill**, not a universally safe/default navigation policy. [Actual matched silent turn replay](../assets/terrain_turn_v11_demo.mp4), seed 12505, analytic final error .1995rad timeout vs learned .1077rad success, both test receipts exactly reproduced; final frames held.

## Continuous composition and original physical obstacles
Separate 12 fresh seed pairs with continuous "turn .55rad → straight .55m → zero-command brake" and no reset between phases. Analytic 6/12 → turn-only 12/12, neither fall or exit. This passed the sequence gate and unlocked eight further fresh original-geometry known-map obstacle route pairs. Original v09 tall box coordinates and fixed/irregular terrain unchanged; no lateral push, no teleport, no easier substitute. Finite path replanning uses ideal pose and known map with collision proxy. Every actual 2ms physics substep is checked for tall-box contact >1N (stop immediately).

| Original geometry benchmark | Complete | Falls | Exits | Obstacle-contact stops | Mean final world X |
|---|---:|---:|---:|---:|---:|
| Analytic primitive | 0/8 | 0 | 0 | 0 | .6326m |
| Learned turn-only | 0/8 | 0 | 0 | 1 | .9511m |

Both fail the full task; learned turn advances farther but adds a contact. **No route promotion.** Stalls/turn or braking timeouts persist. Route outputs are separate from earlier v10 controller comparison; do not confuse identical geometry with identical seeds/controller. No pushed full route claim.

## Reproduce
```bash
python -m benchmark.fetch_assets
python -m training_public.terrain_motion_model_v11 --output training_runs/motion_model_v11
python -m training_public.terrain_motion_model_v11 --turn-only-from training_runs/motion_model_v11 --output training_runs/motion_model_v11_turn
python -m training_public.terrain_turn_route_v11 --source training_runs/motion_model_v11 --gate-source training_runs/motion_model_v11_turn --output training_runs/turn_route_v11
MUJOCO_GL=egl python -m training_public.terrain_turn_demo_v11 --source training_runs/motion_model_v11 --receipt training_runs/motion_model_v11_turn/report.json --output assets/terrain_turn_v11_demo.mp4
```

[Raw first report](../evidence/terrain_motion_model_v11.json.gz) · [turn-only independent report](../evidence/terrain_motion_turn_only_v11.json.gz) · [sequence / obstacle report](../evidence/terrain_turn_route_v11.json.gz) · [training/checkpoint data](../datasets/motion_model_v11) · [numeric MLP](../models/terrain_motion_model_v11.npz).
