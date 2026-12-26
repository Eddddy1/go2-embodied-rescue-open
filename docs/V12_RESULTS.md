# v0.12 — precise arrival, original-gap diagnostics, learned contact braking

Independent experimental branch extending v0.11. Native simulated evidence only. **Restricted predictive arrival skill passes both gates; global obstacle navigation and peak-constrained recovery still fail.** No changes to default main controller or third-party original model tensors.

## 1. Short-distance arrival

A predictive stopping-point teacher around frozen v11 short-horizon motion model, and a new 59D imitation student. 48 teacher training rollouts (41 complete, include failures), 533 measured native action labels, 1,500 optimizer updates. Four target distances .24/.37/.52/.66m ±.025m, matched fixed/irregular and warmup velocities, strict positional, yaw, speed and stable-stance criteria.

| Entire distance cohort | Analytic | Predictive teacher | Student |
|---|---:|---:|---:|
| Validation successful | 13/16 | 13/16 | 15/16 |
| Independent test successful | 14/24 | 22/24 | 19/24 |
| Test falls | 0 | 0 | 1 |
| Test side exits | 0 | 1 | 1 |

All candidates fail wider-domain risk gates. Next freeze both after these diagnostics and restrict to .345–.395m, with entirely fresh cohorts and no fitting/tuning.

| Restricted distance cohort | Analytic | Predictive teacher | Student |
|---|---:|---:|---:|
| Validation successful | 11/12 | **12/12** | 11/12 |
| Independent test successful | 11/20 | **18/20** | 17/20 |
| Test falls / exits | 0 / 0 | 0 / 0 | 1 / 1 |
| Mean final endpoint error | 6.74cm | **2.87cm** | 7.07cm |

Only the predictive teacher qualifies for this isolated restricted range; new imitation student fails. It is a command-level skill using the previously trained dynamics MLP, not an integrated new joint-level locomotion actor. [Model card, labels, exact report reconstruction](TERRAIN_ARRIVAL_V12.md).

## 2. Real original geometry and narrow-gap feasibility
52 actual continuous route runs (40 dev/validation/test, 12 separate actual-pose replan diagnostic): preserve qualified v11 turn and zero-reference gait stopping, use finite major-corner continuous waypoints and conservative clearance refusal. Same original rigid tall obstacle geometry, no push or physics reset, ideal known map/pose. Original route fresh test v11 0/8, 4 physical contacts, no fall or exit; v12 0/8, zero contact/exit, 1 fall, other failures clearance refusal or waypoint miss. Actual-pose bounded replan 0/6 vs0/6, new contact in one; no benefit, no clearance relaxation.

Additional 16 independent native feasibility probes explicitly initialized at gap entrances in the original geometry, body AABB extent and native physical contact checked each 2ms. **First obstacle 5/8 isolated passes (negative side 3/4, positive 2/4), second 0/8.** This proves some first-gap entrances can physically traverse with the original geometry, not that an end-to-end route works. [Continuous route](TERRAIN_CONTINUOUS_ROUTE_V12.md) · [actual pose replan](TERRAIN_ACTUAL_REPLAN_V12.md) · [gap diagnostic](TERRAIN_GAP_PROBE_V12.md) · [5.96s actual selected isolated replay](../assets/terrain_gap_v12_demo.mp4).

## 3. Learned actual contact braking (BC + DAgger)

Two independently initialized 57D classifiers select seven bounded actuator-only action choices. Use actual native matched integration state branches to generate short/long lookahead teacher action labels, then follow chosen action on unchanged live physical state; DAgger labels visited states. Same train bank of actual prior v11 entry states and full train-only dynamic falls; fresh train and DAgger and separate validation/test attempts, **116 newly generated attempts, 110 eligible**. No external force during recovery, no runtime physics simulation search by student, no test data in training. Short 80ms and longer 240ms offline teacher, both execute live 80ms actions.

Both experiments combined **557 actual labels, 25,382 offline branch +24,156 live controls =49,538 control steps /495,380 native 2ms substeps**, excluding evaluation controls. 1,080 optimizer updates; four trained and two selected diagnostic numeric model files. Not PPO, not independently trained locomotion gait.

| Fresh independent test | v06/v08/v11 strict | Selected learned strict | Negative |
|---|---:|---:|---:|
| 80ms teacher, BC selected | 12/24 | 11/24 | 0/12 |
| 240ms teacher, DAgger selected | 11/23 | 11/23 | 0/12 |

Long teacher learned strategy actually activates pre-cap in 12/12 negative cases; 1,705 native extra-torque substeps, horizontal speed at first upright 1.369→1.232m/s vs v11 torque feedback, but peak .865→.877m and no strict recoveries. Thus learning selects adaptive real actuator corrections and reduces speed, yet horizontal displacement already accumulated and cannot satisfy peak cap. Both validation and test gates fail; complete frozen test receipts exactly replay. No promotion.

[Short teacher model card](terrain_learned_contact_brake_v12_model_card.md) · [long teacher card](terrain_learned_contact_long_v12_model_card.md) · [fresh native states](../evidence/dynamic_fall_v12_data).

## Next priorities
1. Integrate only qualified restricted arrival skill at the first-gap entrance and test reproducible entrance acquisition. The second-gap diagnostic suggests the preceding strip crossing and actual locomotion envelope require dedicated terrain skill before full route claims.
2. Prefer early support timing and real contact opportunities over stronger torque after momentum has accumulated; current 80/240ms learning attempts do not address cap. Preserve all failed checkpoints, not only favorable cases.
