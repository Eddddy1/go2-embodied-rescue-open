# Terrain foot-gap v15 experimental residual: model card

- Artifact: `models/terrain_foot_gap_v15.npz`, numeric compressed tensors
  only, SHA-256 `bdbc1b2cc53b181fdd5981c3e23620fbee8ebc8933304ed3d95e4fcd032887f5`.
- Architecture: 89→64 tanh→64 tanh→12 linear, clip to [-1,1].
  Inference: `training_public.terrain_foot_gap_v15.load(path)`.
- Source: original project PPO-trained residual only. External frozen 235D
  gait is separately attributed/pinned by existing rough-reference lock and
  not included in this checkpoint. v11 motion-response model and v14
  predictive entrance remain frozen.
- Data: 18,432 native post-handoff transitions, 100 completed stochastic
  training episodes (27 successes); repeated native supported snapshots
  from train seeds only. No external or real-robot data.
- Intended use: native MuJoCo first-gap diagnostic on original rubble
  geometry *after* the v14 handoff condition, not standalone locomotion,
  hardware deployment, generalized rescue, or certified safe control.
- Limits: foot residual DLS mapping is local differential kinematics,
  not inverse dynamics or a foothold planner. Contact, ray and odometry
  inputs are ideal simulator-derived features. Hard native geometry and
  tall-box force guards remain external to the learned actor.
- Evaluation: disjoint native continuous-route prefix, matched frozen
  gait and deterministic clearance/side-step heuristic. See
  `docs/TERRAIN_FOOT_GAP_V15.md` and raw receipt for outcomes.

- Results: validation frozen3/8, heuristic0/8, learned3/8; test frozen2/12,
  heuristic0/12, learned2/12. Test learned fixed2/6, irregular0/6,
  baseline fixed1/6, irregular1/6. Test tall-box contact increased 1→2;
  body exit 8→8. Both gates fail; retain frozen/default policy.
- Limitations: one selected validation irregular success is not test
  generalization. No verified physical-robot performance.
