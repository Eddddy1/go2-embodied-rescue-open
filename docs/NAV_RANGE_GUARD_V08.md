# v0.8 measured-range swept-footprint guard

Separate fresh experimental protocol around the unchanged old high-level GRU with the measured 235D gait and v0.7 velocity feedback. Approximate ellipse footprint (.36 m half length, .26 m half width), five swept samples over .55 s, planned body command mixed with observed native velocity. Measured horizontal range hits are converted to sensor-relative points; if the proposed command predicts intrusion, substitute the existing reactive range/goal rule, then try bounded pause/turn or halt. No layout map, but exact simulator velocity and preassigned ray geom groups remain; only the new guard arm has heuristic fallback. Sampled ellipse point testing is **not a certified swept collision check** and may miss obstacles or unnecessarily interrupt locomotion.

12 new terrain+barrier layouts (8680–8691) with nominal and synthetic rotated/off-center launch conditions, two arms ×24 = **48 actual native runs**, all same paired XML; no train/test tuning. Same 35 s goal/fall/tall contact/bounds scoring as earlier studies.

| Arm | Reached /24 | Falls | Obstacle contacts | Bounds exits | Timeout |
|---|---:|---:|---:|---:|---:|
| Old GRU + terrain/feedback | 19 | 5 | 0 | 0 | 0 |
| Same with range guard | 19 | 4 | 1 | 0 | 0 |

The guard intervened on 18 high-level decisions across four episodes. It does not improve total goal completion and introduces a tall-obstacle contact despite one fewer fall. No promotion; preserve this failure evidence. The old GRU+terrain+feedback baseline already had zero contacts on this cohort; the guard is not presumed safe. Future work should measure the actual contact footprint and use a learned/verified command safety layer in a fresh cohort.

[Raw paired receipts](../evidence/nav_range_guard_v08.json) · [Config](../configs/nav_range_guard_v08.json)

```bash
python -m benchmark.fetch_assets
python -m training_public.nav_range_guard_v08 --output training_runs/nav_range_guard_v08.json
```
No hardware interface or real robot claim.
