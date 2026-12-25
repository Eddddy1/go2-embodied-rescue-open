# Go2 v0.1 — newly measured training and closed-loop experiments

All artifacts below are newly generated from public procedural scenes. No historical private weights, competition recordings or private test records are distributed. This is a simulated research prototype; the project-owned high-level and residual policies use a frozen separately licensed third-party locomotion backend.

| Area | Measured result | Remaining limitation |
|---|---|---|
| Goal-conditioned GRU | 80 training layouts, 46,080 analytical feature-label steps; 72 native physics comparative trials. Hybrid 18/18; unseen layouts 9/9. | Raw GRU 0/18; heuristic also 18/18. Hybrid slightly shorter/faster, not independent learned navigation. |
| DAgger-style training | 12 actual mixed physics episodes, 1,810 teacher-labelled samples, 365 overlapping sequences, 400 updates. Fresh raw baseline 0/9, adapted raw 0/9; adapted hybrid 9/9. | No raw closed-loop improvement established. |
| Original sensor GRU | 11 native teacher episodes, 1,670 RGB frames (including one rejected timeout); 400 updates, held-out normalized command MSE 0.09665. | Offline only; no true terminal confirmations, insufficient stop/stage ability. |
| Support perception | 2,592 native RGB/LiDAR snapshots (18 disjoint groups), 7,776 corridor labels; calibrated unsafe false support 11/502, unknown false support 0/603. | Safe recall only 45/623 (7.22%); cannot be used as sole safety gate. |
| Support candidate | 576 additional independent frames; stronger-loss candidate safe recall 81/619 (13.09%), unsafe false support 17/507 (3.35%). | Fails the 2.5% false-acceptance target on fresh data. |
| Rubble residuals | 24,576 PPO steps; 150 structured search trials; separate corrected-frame CEM 240 training rollouts. Corrected held-out fixed 2/6→4/6, perturbed 6/6→4/6. | Total 8/12 unchanged, falls 2→4; baseline preferable across mixed terrain, oracle height input, no verified fall recovery. |

## Evidence and downloads

- [Navigation model card](NAV_V01_MODEL_CARD.md), [all 72 trials](../evidence/nav_v01_closed_loop.json), [training curves](../evidence/nav_v01_training_curve.svg), [native replay video](../assets/nav_v01_demo.mp4).
- [Native sensor GRU model card](NATIVE_GRU_V01_MODEL_CARD.md), [DAgger model card](NAV_DAGGER_V01_MODEL_CARD.md).
- [Support model card](support_v01_model_card.md) and [candidate ablation](support_v01_candidate_model_card.md).
- [Residual PPO and structured search](TERRAIN_RESIDUAL_MODEL_CARD.md), [corrected terrain model card](TERRAIN_CORRECTED_MODEL_CARD.md).
- [Numerical checkpoint registry](../models/README.md), [data registry](../datasets/README.md).

Development and test layouts/seeds are recorded in each receipt. The corrected base-frame velocity mapping changes the runtime compared to the earlier oracle-map experiment; its baseline and residual results must be compared within their own paired trial protocol. The three static/synthetic/trajectory data protocols have different units and must not be added as interchangeable demonstration counts. All evaluation is simulation, not victim identification or real robot safety evidence.
