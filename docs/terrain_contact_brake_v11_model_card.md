# v0.11 native lateral inertia braking — measured contact support, no promotion

## Scope and model contract

Two related controller-search experiments address the v0.10 peak-cap failure (rotation faster but continued horizontal translation). They do not retrain the frozen v06 BC actor, do not apply a fictitious external braking wrench, and are **not real-robot safety evidence**. Original v06 prior and v08 recenter are frozen comparators; upstream teacher-dependent attribution and license remain v06. No external original teacher tensors downloaded or redistributed.

Native actual walking-fall generation follows v07: locomotion, controlled external lateral force/roll pulse, fall detection, clear wrench, passive settle, full mjSTATE_INTEGRATION capture. Every recovery arm restores the exact same captured full integration state and continues native simulation; during recovery external wrench is zero. Original source PD30/.8, native target/torque limits; native gait PD25/.5 only while the gait-brake alternative is active. Peak uses planar displacement from captured post-settle origin measured every 2ms native physics substep, not sparse policy sampling. The 4.4s horizon/terminal ≥1s stable criterion and .65m cap remain unchanged. Track first upright, speed at first upright, first cap crossing, relative post-upright excursion and peak additional outward excursion. Direction below is signed perturbation direction, not final body orientation.

Fresh train seeds110700–110709:20 attempts,19 eligible, negative10 positive9. Both controller grids use ONLY this captured train bank. First validation110740–110747:16 attempts15 eligible; first test110760–110771:24/24 eligible. Separate torque validation111040–111047:16 attempts15 eligible, test111060–111071:24/24 eligible. All fresh val/test disjoint, retain noneligible attempts. Fixed two terrain families (flat/raised strip); no claim unseen geometries.

### Capture-point and native gait grid

When measured initial inverted gravity z >.35, upright exceeds .25/.55/.80, at least two loaded feet, horizontal speed>.18m/s and outward speed>.08m/s, within first 75 controls, start single 24-control brake. 12 damped foot Jacobian candidates use measured world velocity + displacement to generate bounded capture-point foot offset, inverse current native leg geometry, 0.13m cap, joint correction .45rad cap, blend with prior/standing target. Four gait candidates instead command negative measured velocity and displacement via source native gait. These are heuristic closed-loop controller parameters, not learned policies. Upon completion, if upright and loaded, ramp to DEFAULT stance. All actuator commands remain native joint/torque constrained.

16 grid candidates ×19 eligible =304 native full-horizon training rollouts, 66,880 controls /668,800 physics steps. Train-only chosen Jacobian mode: upright .8, kv .32, kp .06, blend .85, cap .13m, max delta .45rad, duration24, initial gate .35. Train strict9/19 ties prior.

### Actuator-only contact torque grid (separate)

Earlier support-triggered braking: measured upright −.15/.25/.55 with one or two loaded feet, outward velocity and initial inversion. Every 2ms during active brake, identify real loaded feet (normal force>1N), formulate desired foot force along measured horizontal velocity and displacement (to obtain opposing body reaction through ground). Divide across loaded feet and map through current native translational Jacobian transpose to extra joint torques, combine with original PD and clamp native actuator limits. No body force, teleport, privileged contact prediction, or invented external braking. Desired force cap is a controller target, not a guaranteed actual reaction.

18 grid candidates ×19 eligible =342 full-horizon training rollouts, 75,240 controls /752,400 physics steps. Train-only selected upright −.15, min 1 measured loaded foot, kv170, kp16, desired force cap150N, extra per-joint torque cap10Nm, duration22 controls. In both searches, strict peak+terminal count and family nonregression are prioritized, then fewer cap breaches/lower peak; no val/test tuning. Total 34 candidates, 646 actual training rollouts, 142,120 controls /1,421,200 native physics substeps.

## Independent measured results

| Peak + terminal strict | direct | v06 | v08 | candidate |
|---|---:|---:|---:|---:|
| Capture-point validation | 2/15 | 6/15 | 6/15 | 6/15 |
| Capture-point test | 1/24 | 11/24 | 11/24 | 11/24 |
| Torque validation | 0/15 | 6/15 | 6/15 | 6/15 |
| Torque fresh test | 1/24 | 11/24 | 11/24 | 11/24 |

Both tested controller candidates in their respective 24-state tests: negative0/12, positive11/12, flat6/12 strip5/12. Both validation/test gates fail. Candidate terminal-only success11/24 in each, vs v08 14/24 and 15/24 respectively. Never claim strict success improved.

| Negative-direction test diagnostic | capture-point base | capture-point | torque base | torque |
|---|---:|---:|---:|---:|
| Mean planar peak m | 1.0231 | 1.0037 | 1.0433 | .9902 |
| First-upright mean horizontal speed m/s | 1.0828 | 1.0897 | 1.8752 | 1.7021 |
| Mean relative excursion after first upright m | .1560 | .1403 | .2603 | .2327 |
| Brake activations | — | 7/12 | — | 12/12 |
| Activated before .65m cap | — | 0/7 | — | 10/12 |

Torque arm delivered **1,679 actual 2ms substeps with nonzero extra actuator torque** in the negative heldout subgroup. It reduced mean peak ~5.1% and first-upright velocity ~9.2%, but all12 negative still breach cap. Actual braking is physically constrained and earlier than previous posture-only controls; magnitude/timing insufficient. Late capture-point controller only changes post-cap settling, not pathwise safety. These are actual failure diagnostics on frozen test cases, not used to retune.

## Captured data and verification

All full integration state compact shards under evidence/dynamic_fall_v11_data (train, two validation and two test groups); original full history and state hashes in manifests. Separate brake_entry_train shard regenerated actual early integration-state snapshots at selected controller triggers: 7 capture-point and 12 torque entries, with origin and previous action buffers, state hashes. **This data was captured in post-selection deterministic train replay solely as evidence, not used to train or tune parameters**. All original train per-trial receipts exactly match. Candidate parameter JSONs in configs/, no new neural weights (actual searched engineering controllers, not PPO). Gzip lossless full JSON receipts include all grid outcomes, step counts, first-upright and brake events, peak/full stance metrics, fixed selection and independent test, exact replay. Original frozen direct baseline tested against v10 native prior trace. No default promotion. No further search based on heldout.

## Reproduction

From repository root with pinned assets:

```bash
python -m benchmark.fetch_assets
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m training_public.terrain_contact_brake_v11 --output training_runs/contact_brake_v11
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m training_public.terrain_contact_torque_brake_v11 --train-data training_runs/contact_brake_v11/data --output training_runs/contact_torque_v11
python -m training_public.terrain_contact_brake_capture_v11 --train-data training_runs/contact_brake_v11/data --brake-report training_runs/contact_brake_v11/report.json --torque-report training_runs/contact_torque_v11/report.json --output training_runs/contact_brake_entry
python -m unittest discover -s tests -p test_terrain_contact_brake_v11.py
```

Evidence files terrain_contact_brake_v11.json.gz, terrain_contact_torque_brake_v11.json.gz and terrain_contact_brake_v11_replay.json; actual selected parameters configs/terrain_contact_brake_v11.json, configs/terrain_contact_torque_brake_v11.json. Raw history can regenerate from manifests/seeds. Only compact actual integration states are distributed, no private data. Hardware sensor accuracy, contact estimation, actuator dynamics, arbitrary fall types, real route and field rescue remain unverified.
