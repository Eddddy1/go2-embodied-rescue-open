# v0.7 bounded command tracking adapter for learned navigation and terrain gait

A separate deterministic calibration experiment after the initial terrain backend bridge diagnosis. Keep the v0.3 learned GRU and 235D reference weights unchanged. The high-level GRU still observes horizontal rays and integrated odometry and directly outputs body command. A low-level bounded feedback adapter computes linear/yaw velocity errors from simulator measurements, proportional and leaky integral corrections and decreases forward command when turning. No geometry map, hand-crafted detour direction or new neural model in the adapter. The GRU history remains the intended high-level command, not the modified low-level command; high-level goal stop resets compensation to zero. Exact physical sensor assumptions as in bridge.

6 predeclared gain vectors × 8 new calibration layouts = **48 native calibration trials**. Top 2 by goal completion, contacts, bounds, falls, residual goal distance. Validate on eight fresh cases against unchanged high-level GRU with 45D frozen or 235D terrain gait. Gate requires strict total completion improvement over both and no per-family fall/contact/exit regression. Neither qualifier met, so test the best validation research candidate only (no promotion) on a fresh 12-case cohort and the same two baselines. No re-tuning on test.

| New held-out matched test | Goal reached /12 | Falls | Tall-obstacle contacts | Bounds exits | Timeout |
|---|---:|---:|---:|---:|---:|
| GRU + 45D frozen | 7 | 2 | 0 | 0 | 3 |
| GRU + terrain reference | 4 | 1 | 5 | 2 | 0 |
| GRU + terrain + feedback | **8** | **1** | 3 | **0** | 0 |

The feedback candidate doubles success relative to unmodified terrain reference on these cases and eliminates its two range-boundary exits. It still introduces three obstacle contacts differing from frozen baseline zero, hence strict validation/test gates fail. This supports explicit command tracking but not unrestricted replacement. Future learning should use actual terrain-gait on-policy trajectories and range-based contact guard, with independent closed-loop comparisons. Raw receipts include all training/validation/test trials and chosen coefficients, not a claim of from-scratch policy learning.

[Raw receipts](../evidence/nav_terrain_adapter_v07.json) · [Predeclared config](../configs/nav_terrain_adapter_v07.json).

```bash
python -m benchmark.fetch_assets
python -m training_public.nav_terrain_adapter_v07 --output training_runs/nav_terrain_adapter_v07.json
```
