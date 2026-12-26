# v0.27 — full native course, corridor-envelope and wider-lane ablation

## Scope
A normal-start full navigation course from original v21, including the same physical rubble strips, two tall collision boxes, and goal [3.6,0]. No root pose changes, physics resets, external forces, simplified obstacle geometry or relaxed collision thresholds after time zero. This stage isolates geometric route choice and envelope feedback; it does **not** use the unqualified v25 world model or v26 learned actor for control. The experiment uses oracle pose/known map and the attributed frozen rough locomotion model. It is not autonomous victim search, hardware evidence or a claim of sensor-only operation.

Two frozen comparators: v21 baseline (same v14 prefix, lower second lane) and prior v18 residual integration. Two predeclared diagnostic arms:

- `lower_guard`: same lower lane, measure full collision AABB midpoint, lateral velocity/heading feedback, project lateral demand into the current buffered lane translation interval, taper forward demand to maintain alignment (positive demand retained through the raised strip). The projected command is a soft geometric control heuristic, not a physical clearance guarantee.
- `upper_crossover`: second obstacle's upper passage **.66m** wide instead of lower passage **.58m**. After the same complete first-gap stable handoff, require the whole body's measured longitudinal envelope in the inter-box region [1.49,2.56]m. Perform actual sideways transfer across the original third high strip with x-envelope feedback, then require 15 stable native controls centered in the upper lane before forward continuation. If longitudinal admission fails or the measured x-envelope leaves the free region during a 20ms crossover control, stop and record the additional risk separately. Physical y-envelope, actual tall-box contact and numerical checks remain every native 2ms; the longitudinal crossover admission/exit guard is at 20ms boundaries. No assumed path clearance based solely on the wider nominal geometry.

All arms share the identical v14 prefix (exact common prefix trace, handoff, seed/domain setup), and 480 total second-stage 20ms controls. The crossover consumes that budget (at most 420 controls), not extra time; goal return at most 250 controls. Inward return only when full rear clears second box+.02m, original goal radius .18m, stable 15 controls, no risk/invalid episode. Same actual motor torque-speed contract, full-body |y|≤.8m and tall collider normal force>1N stop. Numerical eligibility samples contact totals and MuJoCo warnings at actual 2ms and uses original physical numerical cap. Calibration/force numbers are simulator diagnostics, not hardware operating limits.

## Fresh paired protocol
Five domains nominal, low friction, mass-high, strip-high, combined as v18; both fixed/irregular geometries per domain. Validation 27200+20i (2 seeds/domain), test 27400+20i (4 seeds/domain), disjoint from previous stages. Both candidate implementations frozen before native evaluation; all attempts retained, no test tuning/selection. 40 validation +80 test attempts, 250,663 +393,753 = **644,416 native 2ms substeps**. All 120 attempts numerically eligible, exact shared prefixes confirmed for each split, with no common-arm eligibility exclusions. Every arm first passage 6/10 validation and 7/20 test.

| Split | Arm | Goal success | Tall contacts | Body y exits | Falls | New crossover x-margin exits |
|---|---|---:|---:|---:|---:|---:|
| Validation | baseline | 1/10 | 1 | 5 | 0 | 0 |
| Validation | v18 | 2/10 | 1 | 4 | 0 | 0 |
| Validation | lower_guard | 3/10 | 1 | 3 | 0 | 0 |
| Validation | upper_crossover | 3/10 | 2 | 2 | 0 | 1 |
| Test | baseline | 1/20 | 4 | 9 | 0 | 0 |
| Test | v18 | 1/20 | 4 | 10 | 0 | 0 |
| Test | lower_guard | 2/20 | 3 | 8 | 2 | 0 |
| Test | upper_crossover | 1/20 | 4 | 7 | 0 | 1 |

Lower envelope feedback improves overall goal count and contact/body-exit counts in these cohorts, but adds two actual test falls (nominal and strip-high) and a low-friction body-exit regression. It **fails the pre-existing domain/fixed-irregular strict nonregression gate**. Wider-lane transfer succeeds 5/6 actual first passage handoffs in validation and 4/7 in test. It introduces one extra x-margin stop per split and one extra validation tall contact, and test full success is unchanged. Mean test goal distance baseline 1.882m, v18 1.873m, lower 1.811m, upper 1.906m. No promotion; individual successful trials never imply a safety-certified policy. A separate future experiment should diagnose first-gap failures and the introduced falls, rather than retrospectively changing the test set or selecting a favorable seed. All exact per-domain success/risk counts, numeric eligibility, stage durations and actual traces are in `evidence/corridor_route_v27/summary.json` and corresponding compressed receipts.

### Actual selected held-out runs
- Lower guard seed **27442**, +12.114% body mass: baseline and v18 both terminate at second obstacle contact (simulated 432.90N); lower guard reaches original goal [3.5421,.0545], error .07952m, **7,990 native substeps**, 15 stable controls, zero tall-obstacle contact, max body edge .76412m. This is one new paired physical route success, not general qualification.
- Upper crossover seed **27422**, ground friction multiplier .67490: actual lower→upper transfer 247 controls (4.94s) after first stable gap, minimum measured crossover x clearance .06128m, goal [3.5569,.0515], error .06715m, 9,410 native substeps, 15 stable controls, zero tall contact. Baseline also succeeds on this seed, so the selected replay demonstrates feasibility of a physically distinct route rather than additional test success. This lane change consumes the same overall control budget, and the route is slower than the lower baseline.

## Reproduce
```sh
python -m training_public.terrain_corridor_route_v27 --out /tmp/corridor_v27 --workers 3
python -m unittest discover -s tests -p test_terrain_corridor_route_v27.py -v
MUJOCO_GL=egl python -m training_public.terrain_corridor_demo_v27 --arm lower_guard --seed 27442 --out /tmp/lower_v27.mp4
MUJOCO_GL=egl python -m training_public.terrain_corridor_demo_v27 --arm upper_crossover --seed 27422 --out /tmp/upper_v27.mp4
```
The replay entry point asserts the same native receipt as the archived independent test before exporting silent video. Only project-generated traces/videos are distributed; upstream model fetched via existing verified public provenance, no third-party checkpoint redistribution.
