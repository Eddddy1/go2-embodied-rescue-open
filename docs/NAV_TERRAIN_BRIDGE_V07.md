# v0.7 learned navigation + 235D gait bridge

This is an independent end-to-end simulation ablation, with *no fall recovery*: the v0.3 learned direct-command GRU uses 72 simulated horizontal range measurements and integrated simulator velocity/yaw odometry to infer bounded body commands at 10 Hz, without a known layout, rule steering or oracle-map plan. High-level network weights unchanged. Compare both GRU and the old map-free reactive heuristic on 45D frozen gait versus the pinned 235D measured terrain actor. No new neural training in this protocol.

12 new procedural layouts (7600–7611, 3 of each previous rotated-barrier family), two fresh initial-state seeds each (7650/7651), four matched arms = **96 actual rollouts**, strict goal/contact/fall/bounds/time criterion. Add three physical low raised strips to each obstacle scene. Horizontal rays include tall scene obstacles; downward scan includes floor and traversable strips by preassigned geometry groups, not a learned segmentation output. Range noise .03 m, dropout 4%. Identical XML hash across all paired arms. No actual robot, object/victim identification, or real sensor validation.

| Arm | Reached /24 | Falls | Tall obstacle contact | Out of bounds | Timeout |
|---|---:|---:|---:|---:|---:|
| GRU + 45D frozen | 11 | 10 | 0 | 0 | 3 |
| GRU + 235D terrain reference | 10 | 3 | 2 | 9 | 0 |
| Heuristic + 45D frozen | 13 | 7 | 0 | 0 | 4 |
| Heuristic + 235D terrain reference | **18** | **2** | 2 | 1 | 1 |

In the six no-tall-obstacle+strip cases, the learned GRU with frozen gait falls 6/6 while the terrain backend reaches 6/6. In three-barrier family, however, GRU+terrain 0/6 vs GRU+frozen 5/6, showing the controller backends are not simply interchangeable. Falls decline but new lateral exits and contacts appear. Heuristic achieves stronger aggregate completion but still introduces contact/bounds failures. Do not promote a simple learned-high-level backend swap; future work must calibrate command tracking or collect on-policy training data with terrain locomotion.

[Full native receipts](../evidence/nav_terrain_bridge_v07.json) · [Config](../configs/nav_terrain_bridge_v07.json).

```bash
python -m benchmark.fetch_assets
python -m training_public.nav_terrain_bridge_v07 --output training_runs/nav_terrain_bridge_v07.json
```
The old navigation entry point retains its exact frozen controller as default; terrain backend is optional. Source reference fetched on demand and hash-verified. No external weights bundled.
