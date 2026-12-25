# Project-generated v0.1 checkpoints

All files below are numeric NPZ tensors, Apache-2.0, newly trained from public procedural simulations; no upstream actor tensors or original private checkpoints are bundled. Follow the associated model card for command lines, configurations, evaluation and limitations.

| Download | Model card / status |
|---|---|
| [nav_v01.npz](nav_v01.npz) | [Goal-conditioned GRU](../docs/NAV_V01_MODEL_CARD.md); hybrid recommended for simulation only |
| [nav_dagger_v01.npz](nav_dagger_v01.npz) | [DAgger correction](../docs/NAV_DAGGER_V01_MODEL_CARD.md); raw failed |
| [native_gru_v01.npz](native_gru_v01.npz) | [Original sensor GRU](../docs/NATIVE_GRU_V01_MODEL_CARD.md); offline |
| [support_v01_weights.npz](support_v01_weights.npz) | [Support perception](../docs/support_v01_model_card.md); calibrated low recall |
| [support_v01_candidate_weights.npz](support_v01_candidate_weights.npz) | [Candidate ablation](../docs/support_v01_candidate_model_card.md); fails false-accept target |
| [terrain_residual_ppo_v01.npz](terrain_residual_ppo_v01.npz) | [Residual PPO](../docs/TERRAIN_RESIDUAL_MODEL_CARD.md); experimental failed progression |
| [terrain_search_v01.npz](terrain_search_v01.npz) | [Structured residual search](../docs/TERRAIN_RESIDUAL_MODEL_CARD.md); legacy frame |
| [terrain_corrected_v01.npz](terrain_corrected_v01.npz) | [Corrected-frame structured residual](../docs/TERRAIN_CORRECTED_MODEL_CARD.md); no mixed-course gain |

The upstream Go2 model and frozen PPO are obtained using `python -m benchmark.fetch_assets`, subject to their own license.
