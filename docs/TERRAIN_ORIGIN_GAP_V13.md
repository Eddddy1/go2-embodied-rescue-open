# v0.13 normal-reset entrance to first original obstacle

This is a **first-gap diagnostic, not a full route**. The two original v09
collision boxes remain in the native MuJoCo scene. All arms start from the
usual randomized origin reset, with no push, no pose reassignment after reset,
no policy/physics state reset at transitions, and ideal simulator odometry.
The v12 isolated entrance initialization is not used.

The staged arm composes the frozen v11 qualified turn-only model, v12
teacher index 1 at short 0.345–0.395 m arrival commands, and the v12 negative
gap follower (0.42 m/s heading-locked, limited lateral correction). A single
short arrival variant rotates back toward the forward heading *before*
entering the gap, when there is more room for turn-induced drift. A finite
entry tracking phase guards actual x∈[0.45,0.81] m, y within 0.065 m of −0.47,
heading error <.15 rad, speed <.16 m/s and upright >.91. Then the existing
gait continues without resets. First-gap success requires x≥1.89 m and 15
consecutive 50Hz stable samples with speed <.12 m/s, heading error <.20 rad,
upright >.92. Strict conservative transformed collision-geom body AABB
must remain within ±.8 m and tall box force must never exceed 1 N; both
checked at 500Hz native substeps. This is a simulator monitor, not a
physical-world safety guarantee. The same guards and success terminal are
applied to the v12 baseline route prefix, which otherwise runs its original
controller. A final interrupted substep is in the terminal receipt, not
necessarily in the control-window trace.

Four development seeds selected variants by first-gap success, risk,
accepted entrance and forward progress in that order. An initial three
two-arrival development variants all failed; a generated XML file race
aborted the concurrent run at validation construction before any validation
receipt was received. Its completed development evidence is preserved
separately. A one-arrival variant was added using development observations
only; the final run uses an isolated cache and one worker. The same final
locked validation/test seeds were evaluated in both arms, with no tuning
after examining them. The model isn't retrained here; the original frozen
learned response and reference gait are used with unchanged parameters.

| Cohort | Baseline v12 | Staged v13 |
|---|---|---|
| Development (selected candidate only) | not run | 1/4 |
| Validation | 0/6 | 0/6 |
| Test | 0/8 | 0/8 |

Validation staged: 4 short arrivals failed, 1 entrance miss, 1 stalled
within the gap at x=1.310 m. Test staged: 3 alignment failures, 1 arrival
failure, 1 body clearance exit, 1 entrance miss and 2 turn timeouts. Test
baseline: 2 falls, 2 lost-clearance stops, 4 waypoint misses. No physical
tall-box collision >1 N in either validation/test arm. The test contains a
body clearance regression, so neither strict gain nor per-family risk gate
passes. **No candidate is promoted.**

One developer seed (14102 fixed terrain) shows feasibility only: actual
initial xy [0.0571,0.0618] m, accepted entrance [0.6103,−0.5334] m,
final [1.9066,−0.5020] m after 12.44 s / 6220 native substeps; max body
edge 0.7179 m, tall-box contact force 0 N. This selected developer example
is not held-out reliability evidence. No whole-route attempt is warranted
on the failed transfer gate. Major failure remains yaw-turn/arrival
composition and lateral drift; first-gap isolated initialized success is
not sufficient to establish ordinary-start route success.

## Reproduce

Use a dedicated verified asset cache (no other process writing generated XML).
The module defaults to one native worker; file lock serializes model
construction across module workers on Linux.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training_public.terrain_origin_gap_v13 --cache /path/to/dedicated/asset_cache --reference-cache /path/to/dedicated/asset_cache/rough_reference_v04 --output /tmp/origin_gap_v13 --workers 1
PYTHONPATH=. python tests/test_terrain_origin_gap_v13.py
```

Raw receipts: `evidence/terrain_origin_gap_v13.json.gz` (44 native trials),
`evidence/terrain_origin_gap_initial_dev_v13.json.gz` (12 repeated earlier
development trials; not counted as independent evidence).
