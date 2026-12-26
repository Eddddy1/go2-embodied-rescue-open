# Live recenter recovery + local replan: independent route integration

After independent isolated native-fall validation/test qualified the refined recenter/direct-stand controller (21/23 vs 11/23 validation, 28/39 vs 19/39 fresh eligible test), this separate route cohort evaluates the fixed chosen parameters, not re-tuned. Same v08 selected reanchor+heading alignment candidate, 235D terrain gait, waypoint criteria and dynamic wrench (20N,35N·m,.20s) as the earlier route experiment, original v06 recovery student. The refined live controller consumes the existing MjData, preserving time, qpos and qvel; the 45D frozen gait is used only for its own bounded recenter phase. Physical floor rays use group5 in the live course. Each control advance increments the original route timer, checks the ±.8m corridor and x bounds, and exits immediately if violated. The full original route stable stance condition is additionally checked for all final 50 updates against pre-settle fall origin, not merely the refined controller's endpoint. The refined controller takes its own fixed 220 actual control updates (unless bounded stop); global time limit unchanged. Peak displacement is reported in each live receipt (relative to isolated controller's post-settle entry); terminal displacement bounds do not establish peak displacement safety. No physics reset, no physical robot, no default change.

Paired fresh seeds 8401–8404 fixed and 8411–8414 irregular. All identical event prefixes through original STUDENT_START match exactly.

| Arm | Success | Falls | Stable recoveries | Exits | Recovery fails | Stalls |
|---|---:|---:|---:|---:|---:|---:|
| v08 replan + v06 | 4/8 | 9 | 5 | 2 | 2 | 0 |
| v08 replan + refined live recenter | 3/8 | 8 | 5 | 2 | 2 | 1 |

Fixed seed 8401 changes from complete to stall. Other route statuses unchanged. The isolated improvement does not establish continuous route improvement; do not promote. Two full actual native evaluations reproduced exact event/outcome/terminal pose/time/recovery receipts, after removing a duplicate trace sample at the handoff (no physical change).

Reproduce after integrating the separate dynamic recovery modules:
```sh
python -m training_public.terrain_route_live_recenter_v08 --reference-cache .asset_cache/rough_reference_v04 --output training_runs/terrain_route_live_recenter_v08
python -m unittest discover -s tests -p test_terrain_route_live_recenter_v08.py -v
```

Raw evidence `evidence/terrain_route_live_recenter_v08.json`, compressed native trace `evidence/terrain_route_live_recenter_v08_traces.csv.gz`. No new learned weight or training claim.
