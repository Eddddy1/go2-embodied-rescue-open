# v0.15 — Grounded foot-space residual training, no promotion

This stage follows v0.14's normal-start two-box feasibility result. It moves below the high-level command: two project-owned trained Cartesian-foot residual models, original physical collision geometry, and separate native diagnostic. Main remains v0.8. All figures are simulation, not hardware rescue.

## 1. Diagnose why the raised strip stalls

Exact v14 replays 14504/14506/14510 of fixed scene stagnation: forward command .376–.416m/s, actual .0068–.0120m/s, actuator torque saturation 0–.0163% in the raised-strip region. Two episodes have substantial leg non-foot contact 78.38N and112.22N mean, one nearly four loaded feet with 1.51N non-foot contact and no effective step. Successful irregular control 14505 traveled .369m/s at .412m/s command. The diagnostic indicates foot placement/step initiation bottlenecks rather than a need to indiscriminately raise torque.

## 2. Actual trained models

| Configuration | Training evidence | Validation | Fresh test |
|---|---|---|---|
| First-gap 12D Cartesian residual PPO | 18,432 native post-handoff controls; 100 completed training episodes, 27 successes; 26 genuine cached train-only handoffs | frozen3/8→learned3/8 | frozen2/12→learned2/12, contact1→2, irregular1→0 |
| Second-gap 5-mode residual student | 222 labels from 1,110 native branches/110,439 physical substeps; 1,200 updates | frozen0/8→student1/8 | frozen0/12→student0/12 |
| Second-gap physical heuristic | No training; same low-level templates, frozen high level | 0/8→2/8 | 0/12→2/12, exits7→9 |
| Region/stance guarded residual | 64 actual normal-start attempts; new development/validation/test | 1/8→1/8, exits5→7 | 1/12→2/12, fall0→1 |

The PPO conditional test mean foot clearance .01339→.01589m, mean non-foot load1.896→3.492N; no test success gain. The learned second-gap student selected heavily imbalanced labels and failed to generalize. Heuristic through both original boxes improved feasibility and whole-body third-strip rear clearance0→3/12 but violated risk non-regression. Guarded residual also fails; a proposed phase-initiation trigger did not activate on development and was not promoted. All original gate outcomes are retained, not selected by test.

## 3. Verified actual video and data

- [Fixed heldout test seed15568, heuristic exact native continuous two-box passage](../assets/terrain_foot_branch_v15_demo.mp4), 19.32s, 9,170 physics substeps, 129 nonzero joint residual controls, 0N obstacle contact, body edge .754m. Not learned policy performance.
- [Irregular validation seed16043, actual trained PPO first-gap passage](../evidence/terrain_foot_gap_demo_v15.mp4), 9.28s, 4,150 native substeps, 2,550 after handoff; 0N obstacle contact, body edge .769m. Selected validation example, not heldout test or full route.
- [Second-gap teacher, retrospective diagnosis and region guard](TERRAIN_FOOT_BRANCH_V15.md) · [model card](MODEL_CARD_TERRAIN_FOOT_BRANCH_V15.md).
- [First-gap PPO protocol](TERRAIN_FOOT_GAP_V15.md) · [model card](MODEL_CARD_TERRAIN_FOOT_GAP_V15.md).

## 4. Next step

Do not skip directly to complete rescue integration. The actual foot-control diagnosis motivates a **phase-aware stepping curriculum**, not more speed tuning: train separately on a supported tripodal step initiation and on snag-release with measured height/clearance, then randomize height, friction and contact state. Use longer horizon progress/foot placement labels and balance nonzero intervention labels, penalize nonfoot snag rather than clearance alone. Freeze test seeds and explicitly require low-layer capability plus no new falls/contacts/exits before integration. Current candidate checkpoints remain experimental. No change to the authoritative main branch or original private archive.
