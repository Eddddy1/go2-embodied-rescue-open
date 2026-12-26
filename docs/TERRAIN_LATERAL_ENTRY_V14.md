# v0.14 continuous lateral entry and first-gap tracking

**Diagnostic, not a full rescue route.** The fixed original v09 tall collision
boxes, terrain and normal randomized origin reset are retained. No push, no
pose assignment, no state reset after initial reset, no geometry relaxation.
The reference 235D actor and v11 learned 0.2s command-response predictor
are frozen. This is a high-level command adapter, not new low-level training.

v13 sequential short-arrival/turn controller is the matched comparator.
The alternative keeps forward yaw, starts lateral motion in open space, limits
forward speed until the target lane y=−.47 m is captured, then follows the
same actual-x crossing target 1.89 m. Acceptance uses x∈[.45,.81], lateral
error ≤.065 m, yaw error <.15 rad, lateral speed <.12 m/s and upright >.91;
unlike v13's stopped entrance gate, this is a dynamic entrance and permits
nonzero longitudinal speed. Thus entrance counts describe each arm's
own handoff acceptance, not a matched stopping endpoint. The strict
first-gap completion metric is identical: crossing x≥1.89 m and holding
15 consecutive 50Hz updates with upright >.92, yaw error <.20 rad and
planar speed <.12 m/s, without native guard violations.
At 500Hz physics substeps, exact transformed conservative AABB collision
geom y edges must remain within ±.8 m and tall-box contact force ≤1N.
These are simulation monitors, not certified real-world safety.

The controller bounds requested command slew, uses measured xy and velocity,
and adds outward velocity correction based on the current actual collision
geometry. The predictive variant generates a finite command grid and
selects using the frozen learned response model, targeting lateral velocity,
heading, planar displacement and expected pose stability. Its soft envelope
penalty extrapolates measured current body extent using predicted displacement
and yaw; it is not a guaranteed swept-volume model. No future simulator
state is observed. Odometry and body geometry are ideal simulator readings.

Development seeds 15100–15105 select among three configurations (18
rollouts) by success, lower risk, more accepted entrances, then progress.
Selected stronger predictive config k=3.1, damping=.4, approach vx=.27,
lateral cap=.34, slew=.22 per 0.2s. Inputs are locked prior to validation
15120–15127 and test 15140–15151. No validation or test tuning.

| Cohort/arm | Completion | Entrance | Body exit | Contact | Fall |
|---|---:|---:|---:|---:|---:|
| Dev direct | 0/6 | 4 | 4 | 0 | 1 |
| Dev predictive 1 | 0/6 | 6 | 5 | 1 | 0 |
| Dev predictive 2 (selected) | 1/6 | 5 | 2 | 2 | 1 |
| Validation v13 | 1/8 | 1 | 0 | 1 | 1 |
| Validation v14 | 0/8 | 8 | 6 | 2 | 0 |
| Test v13 | 1/12 | 1 | 1 | 0 | 1 |
| Test v14 | 1/12 | 10 | 7 | 3 | 1 |

In the test fixed family both arms achieved 1/6, irregular both 0/6.
The candidate raises dynamic entry acceptance but moves failure to physical
lateral tracking through the actual obstacle: measured drift can remain
outward even with inward feedback, and the soft predictor does not ensure
bounded body trajectory. The raw tracking window receipts retain actual
world velocity, yaw, body extent, requested/selected commands, and physical
terminal outcome. E.g. developer seed 15100 predictive config1 at x=1.872,
y=−.634, body lower y=−.794, measured vy=−.288 despite intended inward
command; physics exits ~.005m forward later. This observation is not proof
of a single causal mechanism; it identifies ineffective dynamic command
realization and motivates physical gait/footstep-level control.

Validation and test gates both fail strict aggregate completion gain and
per-family safety non-regression. **Do not replace v13 or default policy.**
One selected held-out fixed seed 15140 completed in 8.30 s (4150 native
substeps), peak body edge .73090m, peak obstacle force 0N, final xy
[2.04294,−.50759]m. An exact replay of this selected single trial is not
representative performance and does not show complete route.

## Reproduce
Use dedicated pinned asset cache to avoid concurrent generated XML races:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training_public.terrain_lateral_entry_v14 --cache /path/to/asset_cache --reference-cache /path/to/asset_cache/rough_reference_v04 --output /tmp/lateral_v14 --workers 2
PYTHONPATH=. python tests/test_terrain_lateral_entry_v14.py
```

Evidence: `evidence/terrain_lateral_entry_v14.json.xz` comprises all 58
native trials including all dev candidates. Prior policy/model artifacts
are unmodified.

Lossless archival XZ (857052 bytes); decompressed JSON SHA-256
`084388db6b1a51f96213aecf9f4acfbdb8e3f9865a3a7cc89460a24761485afe`.
Archive SHA-256 `ab431fc81ea10d5f6a64926e9b85d0f8fccea19d922c16424d67211a1e3650fe`.
The reproduction CLI writes gzip; both contain identical raw JSON.

Post-hoc common geometry-only corridor capture measured from 50Hz traces
(same x/y/yaw/upright bounds, ignoring handoff speed): validation 1/8→8/8,
test 2/12→11/12. Adding common instantaneous planar speed <.16 m/s
reduces these to 1/8→3/8 and 1/12→3/12 respectively. These descriptive
metrics do not change the failed preregistered completion/risk gate.
