# v0.19 Cartesian step-class selector

- Numeric model `models/terrain_cartesian_step_v19.npz` SHA256 `7b1f84e8aecbca1e625c0be32b79194e95e8b1642a6340495de783ab8e456d08`. 23→32→4 classifier, actual stance features and selected leg; no future or test examples.
- 16 independent flat native settled train states, 64 physically simulated profile branches, 102,960 physics substeps and 450 supervised updates. All labels=1 (constant preference); do not infer adaptive skill from training classification.
- Absolute joint targets based on anchored stance/virtual body pose and single-leg Cartesian trajectory, measured recontact, bounded DLS and preload through actuator targets only. No root assignment after onset, no external wrench.
- Locked flat8/8 val, flat12/12 test, low pad12/12 test versus frozen joint hold0, ties fixed analytic profile. Proven isolated physical step, not locomotion/full route/hardware. Strict learned-over-heuristic gate fails; keep experimental.
- [Detailed reproducibility and actual results](terrain_cartesian_step_v19.md).
