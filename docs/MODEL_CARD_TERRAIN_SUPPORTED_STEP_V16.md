# Supported-step v16 classifier: model card

- Checkpoint: `models/terrain_supported_step_v16.npz`, safe numeric NPZ
  (allow_pickle=False), original train-only classifier parameters.
- Architecture 96→64→32→8, tanh hidden; output selects one leg/profile
  from actual support observations. External gait unchanged and separately pinned.
- Native supervision: 25 labels from 200 candidate branch trials /176,000
  native substeps, 1000 supervised gradient updates. 24 labels are flat/low
  strip; only 1 comes from original third-strip all-loaded slow positive-demand
  support. Teacher had zero strict step successes.
- Test domain: original third-strip isolated corrected entry followed by
  actual settle/stagnation capture. 2/14 admitted onset; no success in
  frozen, analytic or learned arms. Validation 2/10 onset, zero success.
- Intended use: **unqualified** simulation diagnostic class selection only.
  Not full-route policy, hardware control, safety certification or successful
  footstep training claim. No default promotion.
- Limits: small imbalanced labels, no successful teacher trajectory, strong
  domain shift from easier supports, ideal simulator contact/odometry.
  Native guard is external to model.
