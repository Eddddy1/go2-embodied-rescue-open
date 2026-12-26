# v20 direct gait PPO (oscillator) experimental model card

- Checkpoint `models/terrain_direct_gait_v20.npz` SHA-256
  `c3843c872d0119b21a026971ef48e3e63fd314e37c84bfa2886d51e5a299078b`.
- Numeric-only NPZ, 81D→64→64→12, tanh hidden, clipped outputs. Original
  project-native PPO weights, no external policy weights included.
- Direct joint targets based on analytic Cartesian phase gait/IK table,
  actual corrections trained with native contacts. 9,216 transitions on flat;
  advancement gate failed, so no low/raised curriculum training occurred.
- Independent all-domain evaluation: zero completion in all arms/splits;
  raised test physical exit increased 0→1 despite foot pair count increase.
- Intended only as unqualified native simulation diagnostic; not hardware,
  controllable navigation command following, reliable gait or full route.
  No default promotion. See `docs/TERRAIN_DIRECT_GAIT_V20.md`.
