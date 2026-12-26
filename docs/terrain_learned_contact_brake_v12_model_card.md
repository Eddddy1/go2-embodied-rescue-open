# v0.12 learned contact-brake gain selection from native physical lookahead

**New actual learned classifier, not a successful peak-constrained recovery replacement.** Prior v06 BC recovery, v08 recenter and v11 torque feedback are frozen comparisons. The v12 short-horizon teacher is not an external neural model: it computes action labels using bounded native MuJoCo actuator responses from matched cloned states, then an independently randomized MLP learns those labels. Only public procedural simulation; inherited v06 teacher attribution applies to frozen prior. No third-party original weights, private data, hardware instructions or deployment assertion.

## Dataset and controller

Input: 57D = 45D source recovery observation, local body linear velocity3, body-frame displacement from captured fall origin3, four measured loaded-foot flags, brake phase fraction and observed remaining peak margin. Controller acts at 4×20ms decisions, native actual torques at 2ms substeps. Initial measured gravity z>.35, an actual ≥1 loaded foot with upright>−.15, horizontal speed>.18 and outward speed>.05 trigger early braking. 22-step maximum brake phase, velocity/stance condition ends brake; then existing prior or ramped DEFAULT standing controller. Identical original dynamic walking/perturb/fall/passive-settle protocol and exact full integration state restore for all methods; no live physical reset, teleport, body force or fabricated support during recovery.

Action choices (7): zero extras; bounded native Jacobian-transpose contact torque with kv100/170/300/450, position feedback, and two bounded downward virtual foot preload alternatives. Desired foot force distributed only to actual loaded feet; realized movement through existing joint actuators and ground contact, extra torque caps ≤18Nm and native clamp; no external force. Parameters are published in numeric config/report. For each training decision, teacher clones current actual full integration state and origin/prev action, evaluates all seven choices for at most 4 controls (80ms) ending at remaining brake horizon, evaluates future native peak, speed, outward velocity, displacement, upright/contact cost. Label argmin is generated from actual simulated outcomes. Live teacher trajectory follows chosen action from unmodified live state. DAgger on-policy student behavior selects its own action; the same teacher relabels current state independently. Branch calculations are offline training labels only, not runtime simulator search. Tests assert branch calls preserve exact live integration vector and actual actuator extra bounds.

Train sources: all 19 v11 archived *actual brake-entry* states with original capture origin and previous action buffers (hash-verified), all19 eligible v11 full train falls, plus 19/20 fresh v12 train cases120700–120709. Entry-only trajectories initialize peak lower bound at entry displacement because historical peak is not in old entry buffer; full-fall examples include actual prior peak chronology. DAgger 15/16 separate train-only dynamic cases120800–120807. Validation120940–120947 (14/16 eligible), fresh test120960–120971 (24/24 eligible) disjoint; no earlier heldout used for fitting. Fixed native same two geometry families, not unseen terrain classes.

## Actual training

Teacher label corpus: 236 observations/actions, class counts [44,3,3,5,105,28,48], 6,132 counterfactual branch controls and 8,778 live teacher/entry controls. On-policy DAgger: 42 additional labels [9,0,0,1,23,7,2], 1,120 branch and 3,300 live controls. Total **278** real action labels, **7,252** branch and **12,078** live controls, **193,300** native physics substeps. Teacher full training strict18/38, negative0/20 (teacher itself cannot solve cap). Network randomly initialized 57→64→32→7 tanh, train normalization from BC only. BC100 epochs/300 optimizer updates, mean CE1.963→.359; DAgger60 epoch/240 additional updates, final loss .260. All observed features, action labels and 7-way actual costs stored numeric NPZ with hashes; separate training and on-policy label counts. No external rewards or copied neural tensors.

Validation independent: v06/v08/v11/BC/DAgger all strict7/14, negative1/8 positive6/6. BC/DAgger both terminal9 vs v06/v11 8 and v08 10; BC negative mean peak .850m vs v06 .895, v11 .871. Candidate selection prefers strict peak gate across all prior arms, no direction/terrain regressions. No candidate passes; BC diagnostic selected by tie lower average peak. Previous v06 remains incumbent.

| Fresh 24/24 test | Strict peak+terminal | Terminal only | −Y strict | +Y strict | Flat/strip strict |
|---|---:|---:|---:|---:|---:|
| Direct | 2 | 2 | 0 | 2 | 1/1 |
| v06 | 12 | 12 | 0 | 12 | 6/6 |
| v08 | 12 | 19 | 0 | 12 | 6/6 |
| v11 torque | 12 | 12 | 0 | 12 | 6/6 |
| v12 BC diagnostic | 11 | 11 | 0 | 11 | 6/5 |

Negative mean peak .901m vs v06 .962 and v11 .911. All12 negative activated, 11/12 before cap, 1,517 nonzero actuator-torque substeps. First-upright mean horizontal speed1.475m/s vs v06 1.535/v11 1.459, post-upright excursion .194m vs .194/.196m. This is not strict peak progress and a positive-direction regression: **both gates fail, no promotion**. Native peak measured every 2ms, unchanged .65m limit and terminal1s stable gate. No claim of trajectory safety. Teacher objective's short predictive horizon and support/velocity response insufficient to prevent aggregate translation.

## Reproduce

Run module training_public.terrain_learned_contact_brake_v12 modes generate_fit, train, generate_test, test in that order with --data training_runs/brake_v12_data --output training_runs/brake_v12_run. Core pinned assets via benchmark.fetch_assets. Tests: python -m unittest discover -s tests -p test_terrain_learned_contact_brake_v12. Numeric selected and separate BC/DAgger in models/, action/config in configs/terrain_learned_contact_brake_v12.json, actual numeric labels in evidence/terrain_learned_contact_labels_v12.npz, lossless full training/test JSON gzip and fresh compact state shards under evidence/dynamic_fall_v12_data. No hardware or route application verified.
