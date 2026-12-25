# v0.4 native contact diagnosis and learned joint-target residual PPO

## Scope

These two original neural residual actors are trained in native MuJoCo simulation against the same fixed third-party pretrained gait actor and BSD-3-Clause Go2 model from the existing pinned asset lock. Project code and newly generated weights/diagnostic traces are Apache-2.0. No private assets, original private competition checkpoints, real hardware deployment, reliable fall recovery, or camera/depth sensor transfer claim. The residual learns joint motor target corrections; the frozen walking actor is still required. Neither candidate is a standalone locomotion policy.

## Contact diagnosis protocol

The original 24 v0.3 baseline test cases are reproduced under the identical native physics and strict corridor. At each 50 Hz control update, collect world contact force and the actual robot-side contact-point velocity using MuJoCo's Jacobian at the contact point, projected on the tangent of the static ground collider. The foot collision geom names FL/FR/RL/RR are mapped per leg. The trace includes loaded foot counts, per-foot normal forces and maximum tangential slip on contacts above 5 N, non-foot contact force separated by ground/raised-strip collider, pitch/roll/upright rotation, longitudinal command, corrected-frame actual body velocity and tracking error.

Threshold events: loaded-contact slip >.25 m/s for 3 consecutive updates; upright <.85 for 3; nonfoot force >5 N for one; longitudinal deficit >.25 m/s for 10. Record onset (not confirmation frame) after startup update 25, and separately after x≥.55 m (approach). First loaded terrain-foot and terrain-nonfoot contact, and preterminal mean over a 1 s window ending .2 s before stop, are preserved. These are proxy measurements sampled at policy frequency, so contact impulses between policy updates are not captured. This is observational failure analysis, not causal proof.

Measured outcomes: 5/24 completions, 9/24 stalls, 10/24 falls. All trials show a launch-speed deficit and at least one raised-strip nonfoot contact; these are not independently predictive. Median trial-level preterminal measurements (window above):

| Outcome | N | Mean loaded-foot max-slip | Mean strip nonfoot normal force | Mean command−actual longitudinal speed | Minimum upright |
|---|---:|---:|---:|---:|---:|
| Success | 5 | 0.250 m/s | 0 N | 0.270 m/s | .987 |
| Stall | 9 | 0.005 m/s | 36.081 N | 0.702 m/s | .954 |
| Fall | 10 | 0.441 m/s | 50.945 N | 0.681 m/s | .750 |

Stall traces often terminate near x≈1.1, 1.6 or 2.1 m (raised steps). The sustained strip non-foot load with near-zero foot slip/progress is consistent with a static snag or body/leg collision, not continuous slipping; falling trajectories have more slip and lower upright values. This motivates a learned contact-aware joint residual rather than further speed coefficient tuning. First-event order alone is insufficient to attribute cause: many successful trials also briefly slip or touch a strip with nonfoot geoms.

Raw receipt: `evidence/terrain_v04_contact_diagnostics.json`; all 50 Hz traces `evidence/terrain_v04_contact_traces.csv.gz` (gzip-compressed CSV). Reproduce via:
```sh
python -m benchmark.fetch_assets
python -m training_public.terrain_contact_v04 --output training_runs/terrain_contact_v04
```

## Matched learned actor comparison

The two MLP residual actors have identical 74→64→64→12 architecture, Tanh hidden units, and twelve continuous action outputs for the hip/thigh/calf target delta of each individual leg. Training uses the corrected-frame frozen base actor at native 50 Hz / 500 Hz physics substeps and unchanged base velocity command. Per-leg residual bounds are ±0.08, ±0.12, ±0.12 radians, low-pass filtered (0.65 prior /0.35 new), and attenuated to .6 on measured loaded stance legs. Startup ramps from zero. The frozen actor is not fine-tuned, and exact-zero residual preserves the original physics rollout (verified by tests).

Both networks observe the existing 45D base policy vector, corrected local linear velocity, four foot load estimates, four loaded slip estimates, and twelve previous residuals. This is simulator proprioception plus contact proxies. The 6 range channels are zero-masked in the proprio/contact arm; the ray/contact arm reads six actual downward MuJoCo raycast heights relative to the known simulated floor. Both inputs have the same dimension and model capacity. Neither uses oracle strip coordinates; the rays rely on simulated body pose and noise-free floor datum. Contact-point velocity is a simulator-only proxy, not a verified robot sensor.

PPO uses CPU Torch 2.7.1, SB3 2.7.0, zero-mean action-head initialization, log_std −1.5, n_steps 512, batch 128, 4 epochs, lr 2.5e-4, gamma .995, GAE .95. Each arm receives 24,576 native steps across three height scales .65/.85/1.0 (8,192 steps each), with fixed/perturbed layouts initially and additional irregular layouts in later stages. Independent deterministic training-layout RNG produces episode seeds in [10000000,20000000); same stream and budgets, differing episode lengths may yield differing sampled episode counts. Reward combines forward progress, velocity tracking, upright/side error, slip and nonfoot force penalties, residual magnitude and smoothness, and terminal success/fall/stall bonuses. Train stage changes reset the unfinished episode; completed episode receipts may not sum to the exact physical step budget.

Independent validation: 3 seeds per family, strict total success improvement and no family fall/corridor increase. Final holdout: 6 fresh seeds per family, evaluate baseline and both predeclared actor arms without test-based tuning. All train, validation and test seed groups are disjoint from each other, previously diagnosed v0.3 cases and v0.3 development splits.

## Reproduction and safety limits

```sh
python -m pip install -r requirements-residual.txt
python -m benchmark.fetch_assets
python -m training_public.terrain_joint_ppo_v04 --output training_runs/terrain_joint_ppo_v04
python -m training_public.terrain_joint_ppo_v04 --checkpoint-dir models/terrain_joint_v04_replay --output training_runs/terrain_joint_ppo_v04_replay
python -m unittest discover -s tests -p test_terrain_joint_ppo_v04.py -v
```

For checkpoint-only replay, use a folder containing the two released NPZ files named `proprio_contact.npz` and `ray_contact.npz` respectively (copy/rename from `models/terrain_joint_proprio_v04.npz` and `models/terrain_joint_ray_v04.npz`). NPZ contains only numeric affine arrays and a ray-mask bit, shape and finite validation, no pickle execution. Deterministic exported actor outputs are checked against SB3 predictions at export. Both checkpoints are experimental; the frozen baseline remains default unless all promotion gates pass. Fall termination is not physical stand-up or a certified stop controller.

## Measured training and evaluation

| Arm | Native steps | Completed train episodes | Completed train successes | Completed train falls |
|---|---:|---:|---:|---:|
| proprio_contact | 24,576 | 53 | 28 | 8 |
| ray_contact | 24,576 | 52 | 29 | 8 |

| Split / terrain | Baseline success/falls | Proprio-contact success/falls | Ray-contact success/falls |
|---|---:|---:|---:|
| validation / all | 2/9, 6 | 3/9, 4 | 2/9, 5 |
| validation / fixed | 0/3, 3 | 2/3, 0 | 1/3, 1 |
| validation / perturbed | 2/3, 0 | 1/3, 1 | 1/3, 1 |
| validation / irregular | 0/3, 3 | 0/3, 3 | 0/3, 3 |
| test / all | 11/18, 4 | 11/18, 4 | 9/18, 5 |
| test / fixed | 4/6, 0 | 5/6, 0 | 3/6, 1 |
| test / perturbed | 5/6, 1 | 4/6, 2 | 4/6, 2 |
| test / irregular | 2/6, 3 | 2/6, 2 | 2/6, 2 |

Validation: proprio-contact increases aggregate success 2→3/9 and reduces falls 6→4, but the perturbed family falls 0→1; ray-contact does not improve total completion and also adds a perturbed fall. Neither passes the predeclared family gate. Frozen baseline was selected before holdout evaluation. Independent test: proprio-contact has identical mixed success 11/18 and falls 4/18, nominal success 4→5/6, perturbed success 5→4/6, irregular falls 3→2 but perturbed falls 1→2. Ray-contact declines to 9/18 success and 5/18 falls. Thus these genuine matched-budget low-level experiments do not establish terrain-ray benefit or overall robust gait improvement. No post-test actor selection or parameter tuning.

Training curve `evidence/terrain_joint_ppo_v04_training_curve.csv`; complete trial and training receipts `evidence/terrain_joint_ppo_v04.json`.
Checkpoint models/terrain_joint_proprio_v04.npz: SHA-256 `e5463d6719a2131e2d8adf3a7e19b94d9c9e2ddfbfc8b1d3cccbef18922045d7`.
Checkpoint models/terrain_joint_ray_v04.npz: SHA-256 `7594fc600c8d8f5f545eade5500416f6907874af7eddc44e2fad162a7543aaa2`.
