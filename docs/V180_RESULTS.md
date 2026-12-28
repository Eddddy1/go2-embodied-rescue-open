# v178–180 — actual arc-motion qualification and final research closure

**Limited experimental qualification, no default promotion.** Parent
`experiment/v177-heading-time-diagnosis` at
`2267cae9a2e9c617db927e96269a9ab343f086ff`.
The original U-shaped navigation analysis identified physical turn-time
occupation; neither reverse nor heading-cost A* delivered a useful
independent result. Do not retry those parameter sweeps.

| Phase | Real normal-origin simulation executions | Native 2 ms steps |
| --- | ---: | ---: |
| v178 flat matched pure yaw / simultaneous forward-yaw | 16 | 36,000 |
| v179 fresh development route pairs | 16 | 275,070 |
| v180 independent route pairs (fixed protocol) | 24 | 410,220 |
| **Total** | **56** | **721,290** |

All 56 numerically valid; no additional rendered images, gradients, short
counterfactual branches or original obstacle-course attempts. Archive-only
arithmetic and graphics after the trials perform zero dynamics updates.

## v178: fixed physical stimulus qualification

Eight flat matched normal-origin pairs, four per requested turn sign.
Same start and physical parameters, frozen PPO. Both apply ±0.8 rad/s yaw
for 3 s followed by 1.5 s zero; candidate adds 0.18 m/s longitudinal
command. Existing command startup ramp remains. Actual qpos, qvel, ctrl
at 20 ms, 100 ms pre-ramp commands and native receipt are archived.
Physical yaw is unwrapped from actual quaternion; longitudinal and
lateral motion integrate consecutive actual translations using midpoint
actual yaw. No use of true pose in control. Qualification is frozen in
source and protocol: all eight pairs must retain ≥90% signed turn,
≥0.08 m actual added forward, upright≥0.85, base≥0.19 m,
no physical/numeric failure, final planar speed≤0.10 m/s.

All 8/8 qualify. In the two signs, pure yaw ~1.016/1.061 rad,
arc ~1.086/1.196 rad; actual body-forward progress 0.061/0.055 →
0.253/0.300 m. Added 0.192–0.245 m, signed yaw ratio 1.069–1.126.
Minimum upright .99899, base .30580 m; maximum terminal planar
speed .000702 m/s and yaw speed .004985 rad/s. Flat rotation/translation
of initial pose is nearly dynamically equivalent, not diversity of
terrain or perturbation. The pure turn itself has nonzero longitudinal
and lateral drift: do not interpret added command integral as motion.

## v179: one closed-loop candidate, unchanged original route

The candidate subclasses the original censored-map tracker, keeping its
path, raw range, odometry, speed boost, and physical goal unchanged.
Only original pure turns with target error 0.30–0.70 rad and original
goal distance >0.65 m are eligible. It checks the exact original
inflated grid (0.55 m), finite measured turn clearance (0.60 m), and
the original 0.42 m or shorter target-dependent segment in five angles
from current yaw toward target. Each must pass original grid/corner
and 0.48 m live range-distance checks, and finite non-saturated hits
must exist. Empty/saturated returns are not a clearance certificate.
When all pass, add the qualified +0.18 m/s while leaving yaw unchanged.
No change to 38 s physical limit, 0.35 m goal, numeric, collision,
fall or bounds checks. A sector test on noisy range/map is not formal
continuous swept-body collision safety.

Frozen development gate requires no lost goal or candidate physical
risk, all valid, zero forward-guard violation, and one gained original
goal or ≥2 U residual gains ≥0.15 m. Independent gate requires an
additional actual goal with no old loss or new failure. The source hash,
fixed dev/test layout seeds and flat qualification hash are recorded in
`route_protocol_lock.json` before development execution.

Fresh development 8 pairs, 5 U + compact/L/stagger:
**3/8 → 4/8 physical goals** (U 1/5→2/5). No lost/new unsafe case,
16/16 valid, 229 actual arc ticks, zero forward-guard violations.
17913 gains a goal. U median residual gain 0.0 m; 17909 worsens.
Meets frozen development gate; no parameter updates before test.

## v180: independent 12 layout pairs

| Metric | Original / guarded arc |
| --- | --- |
| Physical goal reached | 5/12 / 6/12 |
| U-shaped goal reached | 2/8 / 3/8 |
| Original old goals retained / lost / gained | 5 / 0 / 1 |
| Compact goal | 2/2 / 2/2 |
| L goal | 1/1 / 1/1 |
| Stagger goal | 0/1 / 0/1 |
| FALL / OBSTACLE_CONTACT / OUT_OF_BOUNDS | 0 / 0 |
| Actual arc ticks | 0 / 366 |
| Actual forward-guard violations | 0 / 0 |
| U turn occupancy (100 ms ticks) | 930 / 1,006 |
| U median paired endpoint gain | 0.0 m |
| Actual 20 ms root observation arrays | 12 / 12 |

The additional goal is 18029 (residual .575→.346 m).
18001 never activates the arc (residual 3.74 m both).
18013 substantially worsens (.646→2.205 m); 18017 also worsens
(1.032→1.070 m); 18021 improves (1.323→.926 m), still a timeout.
Stagger 18002 remains a timeout with residual 3.745→3.773 m.
In the five retained goals actual completion time decreases by median
1.32 s. Different seeds from v177; do not compare 2/8 baseline with
v177's separate 0/8 as same-cohort recovery.

Actual arc episodes: 69 complete contiguous sequences in independent
test; 36.6 s total, all 69 have positive cumulative body-forward
displacement, 4.51276 m cumulative, median episode speed .13520 m/s.
These are correlated within routes and descriptive, **not** a controlled
same-state causal estimate of the added speed. Duration ranges 0.1–1.4 s,
shorter than the 3 s flat stimulus. No evidence of reduced turning time;
in fact U turn occupancy increases. Actual added goal and retained
goal durations support a modest limited benefit, but the effect is one
independent success, the U median is unchanged, and a large regression
remains. Freeze, keep as independent research candidate, do not promote
to main or claim new terrain safety.

![Actual held-out native paths](../assets/nav_arc_v180_paths.png)

## Reproduction and archive

Install the repository-pinned requirements including optional marker
dependencies for shared receipt utility; obtain pinned public assets via
`python -m benchmark.fetch_assets`. All commands from repository root:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m training_public.nav_arc_probe_v178 --cache .asset_cache --out evidence/nav_arc_v178 --workers 6
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m training_public.nav_arc_route_v179 --cache .asset_cache --out evidence/nav_arc_v178 --split development --workers 6
# Test only after frozen development qualification; do not tune on test.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m training_public.nav_arc_route_v179 --cache .asset_cache --out evidence/nav_arc_v178 --split test --workers 6
python -m training_public.nav_arc_analysis_v180 --data evidence/nav_arc_v178 --plot assets/nav_arc_v180_paths.png
python -m unittest discover -s tests -p test_nav_arc_v180.py -v
```

The original archived lock `evidence/nav_arc_v178/route_protocol_lock.json`
binds source and flat summary, and `protocol.json` defines flat qualification.
A route's 20 ms root qpos/qvel, original estimated pose/command trace,
actual finite-hit scan and exact bit-packed blocked map for every
executed arc are retained. Regression recomputes sampled sector
eligibility from preserved inputs, verifies archive hashes, compares all
reported quantities and fails on empty/saturated scans. Separate
[overnight research synthesis](OVERNIGHT_RESEARCH_20261228.md) gives
all phase decisions and evidence limitations.

### CI dependency receipt

The initial v180 full training workflow (52202791978) failed at test collection because the new arc tests share the historical native Trace utility in the optional marker module, which imports OpenCV. The local environment and the independent marker job already had the pinned optional dependency. The repair installs `requirements-marker.txt` only in the full-suite CI environment alongside the existing training requirements; navigation/core requirements, recorded experiment source hashes, physics, admission criteria and data remain unchanged. No result or test assertion was weakened.
