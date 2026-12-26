# v0.12 isolated original physical gap feasibility

A diagnostic, not a whole route. Explicitly initialize the robot at each gap entrance in the unchanged v09 physical obstacle geometry (no push). After the initial state, never reset/assign pose. One fixed native gait command controller (.42 m/s forward, bounded lateral and yaw feedback), no tuning. Strict world-Y collision-geom AABB boundary ±.8m and physical tall-box contact >1N monitored each 2ms substep. Complete only after the rear clears the selected obstacle and stable low-speed brake samples hold; the robot does not need to traverse the other obstacle or approach from the original route origin.

| Original obstacle / side | Gap width | Complete | Failures |
|---|---:|---:|---|
| First / negative Y | .66m | 3/4 | 1 contact |
| First / positive Y | .58m | 2/4 | 2 body-clearance exits |
| Second / negative Y | .58m | 0/4 | 2 body-clearance exits, 2 timeouts |
| Second / positive Y | .66m | 0/4 | 2 contacts, 2 timeouts |

Total 5/16 complete, all first obstacle; no full-route success. The first original gap is physically traversable under some correct entry conditions, even with the stronger body-envelope constraint. Second original obstacle remains unsolved in this upright initialization and fixed gait. Four matched seeds across each gap, fixed/irregular terrain; no evidence of hardware safety. [Full native report](../evidence/terrain_gap_probe_v12.json.gz).

Reproduce `python -m training_public.terrain_gap_probe_v12 --output training_runs/gap_probe_v12`.

[Actual selected isolated first gap replay](../assets/terrain_gap_v12_demo.mp4), irregular seed 13801 from negative-Y entrance: 2,490 actual 2 ms substeps (4.98 seconds), 0 N obstacle contact, peak sampled body edge .6680m; exact receipt match. The silent video holds final frame and lasts 5.96s; **not a complete route**.
