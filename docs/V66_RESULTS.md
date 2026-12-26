# v66: frozen validation and locked test

| Arm | Val success /8 | Locked test /16 | Test obstacle contacts | Test bounds exits | Test timeouts |
|---|---:|---:|---:|---:|---:|
| Reactive | 5 | 8 | 0 | 3 | 5 |
| v03 DAgger GRU | 5 | 10 | 6 | 0 | 0 |
| Scan-only occupancy | 0 | 0 | 0 | 0 | 16 |
| Accumulated occupancy | 0 | 0 | 0 | 0 | 16 |

All four U traps: GRU contact 4/4 and heuristic timeout 4/4;
for staggered barriers, GRU contact 2/4 and heuristic out of bounds
3/4 plus timeout 1/4. Both learned and rule controllers solved 4/4
each compact and L-corner family. Grid variants timed out even on
retention layouts, so absence of contact **does not** establish
safety or a navigation improvement. Locked grid test mean travel
1.392m scan-only and .743m memory; both record zero no-path calls
on average. No default change, no learning.

128 paired physical routes / 1,810,700 counted native 2ms steps,
plus 15 distinct constant-command probes / 37,500 substeps
(total 1,848,200 for this batch; separate from route counts).
All numeric valid, zero warnings. The probe reveals that planner
output must be validated against actual locomotion command tracking.
Next experimental direction: smoother line-of-sight or stable
waypoint tracking with verified feasible command magnitude, explicit
turn–translate phases, clearance-conditioned stop, and a matched
controller-only ablation. First test on fresh development cases;
retain independently locked evaluation, do not raise all speed
commands blindly or treat increased progress as safety.

Reproduce:
```bash
python -m training_public.nav_memory_v64 --cache .asset_cache --out /tmp/nav_v64 --workers 6
python -m training_public.nav_velocity_probe_v64 --cache .asset_cache --out /tmp/nav_v64/velocity_probe.json
python -m unittest tests.test_nav_memory_v64 -v
```
Complete raw route/trace JSON is losslessly gzip compressed, and
constant-command probe trajectories and summary are versioned in
`evidence/nav_memory_v64`. Release branch only.
