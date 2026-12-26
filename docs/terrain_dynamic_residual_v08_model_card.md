# v0.8 constrained dynamic recovery — native residual PPO and static mirror diagnostic

## Scope

Simulation-only continuation of v0.7 actual walking-fall protocol. v0.7 showed 38/39 final upright but only 18/39 strict bounded recoveries, with negative-Y falls all overshooting the .65m final displacement cap. This experiment uses the identical success criterion and native physics: actual gait, externally applied randomized perturbation, passive settle, full mjSTATE_INTEGRATION capture and exact matched restore. It is **not real-world fall recovery or route-level deployment**. No private data/third-party actor tensors distributed. Frozen v06 teacher-trained student is the project prior; its teacher and licensing attribution remain in v0.6 documents. Recovery actor is not a published FR-Net mass-contact model.

New train 80700–80723 (48/48 eligible), validation 80740–80751 (22/24 eligible), test 80760–80779 (38/40 eligible), signed perturbation both ways and flat/strip alternating. No test pose in training or validation; all new state capture files generated using v0.7 native protocol. Training bank adds only v07 train44 and DAgger22 eligible captured states (114 eligible total), not its validation/test. State manifests contain actual force, pulse, impulse, histories and hashes. Actual capture includes velocities, controller state, time and integration warmstart; no pose manipulation before recovery. Compact numeric shards contain each attempted trigger and captured settled state; original full histories regenerate from deterministic seed procedure. Evaluation uses the same integration state for each arm and verifies exact restore, no state renormalization or pose substitution.

## Native on-policy PPO

Frozen prior 45D v06 BC actor with source PD30/.8, curled reference and clipped action±10. Residual MLP (65→128→64→12 tanh) receives prior 45D source observation, body-frame simulator odometry displacement from captured fall origin (3), body linear velocity (3), downward-ray local height (1), elapsed fraction (1) and prior raw action (12). These extra channels are measured native simulator signals, not demonstrated physical hardware inputs. Residual is bounded ±1 times a **3.0 raw-action scale**, corresponding to ≤.75 rad joint-target adjustment before native joint clamps. Prior action remains unchanged when residual is zero (tested exactly). Training reward explicitly includes upright, height, three/four loaded-foot support and stable pose bonuses, displacement quadratic and penalty beyond .52m, displacement-change shaping, speed/omega and smoothness regularization, terminal strict success reward. Full success gate unchanged: 4.4s horizon and final continuous ≥1s stable upright, height .24–.43m, speed <.18m/s, angular speed <.4rad/s, ≥3 loaded feet, final displacement <.65m. This is terminal bounded criterion, **not a guarantee peak displacement below .65m**, peak measured separately.

Two workers, separate balanced negative/positive perturbation banks, 65,536 actual on-policy native control interactions, 296 completed stochastic training episodes, **0 strict stochastic training successes**. Rollout mean reward improved from −1.207 to +.523, but this did not establish recovery success. Intermediate actors exported at rollout boundaries, final actor after final update. Validation checks each 16,384 / 32,768 / 49,152 / 65,536 checkpoint; all 10/22 strict, left0/12, right10/10, upright22/22. Prior 10/22 strict, left0/12 right10/10. Candidate selection requires strict aggregate improvement and noninferiority for both directions and terrain families. No validation candidate passes; 16,384 diagnostic chosen by tie lowest aggregate displacement; prior retained. Frozen diagnostic is independently tested, not promoted from test observations.

| Fresh test | Strict success / eligible | −Y | +Y | Flat | Strip | Upright | Mean final shift |
|---|---:|---:|---:|---:|---:|---:|---:|
| Same-PD direct | 5/38 | 0/20 | 5/18 | 2/19 | 3/19 | 13/38 | .673m |
| v06 BC prior | 16/38 | 0/20 | 16/18 | 9/19 | 7/19 | 36/38 | .672m |
| v07 BC continuation (previous unselected) | 18/38 | 1/20 | 17/18 | 10/19 | 8/19 | 36/38 | .624m |
| v07 DAgger continuation (previous unselected) | 18/38 | 1/20 | 17/18 | 10/19 | 8/19 | 36/38 | .623m |
| v08 residual diagnostic | 17/38 | 0/20 | 17/18 | 9/19 | 8/19 | 36/38 | .664m |

Test candidate gate alone passes (17 vs 16), but validation gate failed, negative-Y strict successes remain zero: **no promotion, v06 remains incumbent**. v07 unselected continuation improvement on this new cohort is descriptive only; it did not pass its own prior validation. v08 candidate and all four training snapshots retained under models; source and numeric loading strict. Candidate checkpoint exact matched replay from compact state archive is separately recorded. Training curves and all episodes are provided, including stochastic failures, per-trial peak displacement and state hashes.

## Episode-static mirror selector diagnostic

The v07 per-step gravity-sign switches were unstable. Here, one original/mirrored external companion teacher choice is made **once, at captured-fall start**, from measured initial local angular velocity, projected gravity and local linear velocity. No perturbation sign, world map/position or trial seed enters the selector. Pair original and mirrored teacher on the 48 new train states; evaluate finite single threshold grid, maximize strict success subject to direction and terrain noninferiority (then balance and displacement). Training picks scaled gyro_x <=0.27852 -> mirrored; train 27/48 vs original22/48 (left6 successes). Fresh validation22 states: selected8/22 vs original10/22 (left0, right8 vs10), fails gate. Freeze diagnostic, generate entirely new 80960–80979 test: 36/40 eligible, static selector13/36 vs original16/36 (left1/20 vs0; right12/16 vs16). Fails both validation/test gates, no promotion. No original teacher weights included. This is a failure to generalize measured single-feature episode choice, not a new trained policy. Full paired outcomes and grid evidence retained.

## Reproduction

```bash
python -m benchmark.fetch_assets
python -m training_public.terrain_dynamic_residual_v08 generate_fit --data training_runs/dynamic_v08 --output training_runs/dynamic_v08_run
python -m training_public.terrain_dynamic_residual_v08 train --data training_runs/dynamic_v08 --output training_runs/dynamic_v08_run
python -m training_public.terrain_dynamic_residual_v08 generate_test --data training_runs/dynamic_v08 --output training_runs/dynamic_v08_run
python -m training_public.terrain_dynamic_residual_v08 test --data training_runs/dynamic_v08 --output training_runs/dynamic_v08_run
python -m unittest discover -s tests -p test_terrain_dynamic_residual_v08.py
```

Mirror diagnostic uses `python -m training_public.terrain_dynamic_mirror_selector_v08 {select,generate_test,test}` in order with `--data training_runs/dynamic_v08 --new-data training_runs/dynamic_v08_mirror --output training_runs/dynamic_v08_mirror_run --checkpoint /tmp/frnet_teacher.pt --temporary-npz /tmp/actor.npz` after verified on-demand external checkpoint acquisition via v06 fetcher. No external original weights redistributed. Main numerical training and evidence are project Apache-2.0; inherited teacher-dependent prior/diagnostic attribution retained as v06. Hardware, real odometry, perception of nearby collision risk, arbitrary falls, route resumption and real safety are not verified.
