# v0.12 separate actual-pose replan diagnostic

Fresh matched parity-balanced seeds 12820–12825, original tall-box geometry, no external push. The prior development-selected finite-target parameters remain fixed, and the same learned turn-only adapter remains frozen. At most two extra replans following lost line clearance or waypoint miss. On retry, brake if moving; replan from actual pose only if its grid cell remains free under the unchanged inflated mask. Do not relax margins, snap to a different initial pose, ignore collision or count a substitute goal. Actual native substep contact and per-update corridor/fall/time guards unchanged. No state reset.

| Arm | Complete | Fall | Exit | Contact | Other |
|---|---:|---:|---:|---:|---|
| v12 | 0/6 | 0 | 0 | 0 | lost clearance5, waypoint miss1 |
| Actual-pose replan | 0/6 | 0 | 0 | 1 | occupied start3, lost clearance1, waypoint miss1 |

An actual-pose retry can itself enter an inflated occupied cell; three cases refused to continue there, one made physical obstacle contact. The unchanged geometry still fails; no promotion or successful replay claim. 12 additional native rollouts; trace and full per-case receipt `evidence/terrain_actual_replan_v12.json.gz`.

Reproduce: `python -m training_public.terrain_actual_replan_v12 --reference-cache .asset_cache/rough_reference_v04 --output training_runs/terrain_actual_replan_v12`.
