# v67–69: native locomotion feasibility and lookahead navigation

## v67: isolate the frozen 45D locomotion interface

v66 found that a short-waypoint velocity request of approximately
0.2 m/s did not produce meaningful forward translation. We now test
nine constant body command triplets over five seconds on unoccluded
flat ground, each at three fresh randomized initial XY/yaw positions
(27 probes, **67,500 actual 2-ms MuJoCo calls**). These are not distinct
dynamics seeds, route trials, or hardware observations. We compute
mean speed from odometry path increments and yaw rate from unwrapped
gyro odometry over the post-1-second interval.

| command vx, vy, yaw rate | observed speed m/s | observed yaw rad/s |
|---|---:|---:|
| 0, 0, 0.4 | .0179 | .0528 |
| 0, 0, 0.6 | .0471 | .2025 |
| 0, 0, 0.8 | .0583 | .3882 |
| .4, 0, 0 | .2160 | -.0228 |
| .48, 0, 0 | .2791 | -.0282 |
| .55, 0, 0 | .3260 | -.0296 |
| .48, 0, .2 | .2812 | .0842 |
| .48, 0, .4 | .2837 | .2048 |
| .48, 0, .6 | .2827 | .3345 |

All probes ran the full five seconds, numerically valid with zero
warnings. The measured yaw response is strongly attenuated at low pure
yaw commands and the robot translates slightly even when commanded to
turn in place. This calibration does not guarantee obstacle clearance.

## v68: controller-only ablation

Inspired by the lookahead structure in [Coulter, 1992](https://publications.ri.cmu.edu/storage/publications/pub_files/pub3/coulter_r_craig_1992_1/coulter_r_craig_1992_1.pdf)
and motion-aware velocity feasibility in [Fox et al., 1997](https://ieeexplore.ieee.org/document/580977),
not a reimplementation of either pure pursuit or DWA. Use v64 occupancy
evidence, inflated grid planning, the same 72 noisy/dropout sensor rays
and integrated odometry. A stable up-to-.8-m lookahead target is checked
for segment and diagonal-corner clearance, preserving it until close or
blocked. If the heading error exceeds .30 rad, turn at .8 rad/s;
otherwise request .48 m/s forward and bounded yaw only if a short future
segment (up to .42 m) is free of inflated cells and live detected
obstacles maintain .48 m clearance. Unknown or saturated returns remain
ambiguous; the guard checks **observed** obstruction, not guaranteed
free space, and pure yaw itself is not certified collision-free.
The model, action limits, 38s budget, .35m native goal criterion,
noise/dropout, start offset, and evaluator are unchanged. True scene
geometry is used only for offline path admission and evaluation.

Fresh matched layouts, 8 development/8 validation/16 test, seed
families compact/U/staggered/L, with 1200-offset robot seeds; compare
heuristic, v03 direct GRU, old memory grid, new scan-only lookahead,
new memory lookahead. Both new arms share all control parameters;
the only difference is occupancy history. No learning updates.
No tuning on validation/test. No automatic promotion.

## v69: independent closed-loop validation and test

| Arm | Dev goal/8 | Val goal/8 | Test goal/16 | Test contacts | Test exits | Test falls | Test mean travel m |
|---|---:|---:|---:|---:|---:|---:|---:|
| heuristic | 4 | 4 | 8 | 0 | 3 | 0 | 3.842 |
| GRU | 4 | 6 | 9 | 7 | 0 | 0 | 4.209 |
| old memory grid | 0 | 0 | 0 | 0 | 0 | 0 | .779 |
| scan lookahead | 2 | 2 | 3 | 0 | 0 | 0 | 3.258 |
| memory lookahead | 1 | 3 | 3 | 0 | 0 | 0 | 2.075 |

The new tracker moves and obtains 3/16 goal completions per arm versus
0/16 for the short-waypoint memory grid on the **same** new test layouts.
All six lookahead successes are compact-scene runs (three layouts per
arm, not six distinct layouts); none solves the locked U, staggered, or
L layouts. The plain heuristic and GRU are faster and more successful
but have explicit out-of-bounds or contact failures respectively. No
safety or overall performance claim: each lookahead arm still times out
13/16 times. In timeout episodes 2375/4940 (48.08%) scan-only and
3722/4940 (75.34%) memory controller ticks returned a blocked action.
Mean terminal odometry XY error was small (.00675/.00419 m).
The archived counts do not distinguish the grid-segment and live-point
guard veto, so do not infer that either one alone caused the failure.
A real inconsistency is that planner inflation is .43 m but the live
guard uses .48 m; the next controlled experiment should instrument both
vetoes independently, and test planning with a consistent clearance
and uncertainty margin, **not** relaxing the guard. Treat U-shaped retreat
as a topology problem and use separate fresh seeds; retain bounded
physical command range, ground-truth-independent runtime, and native
goal/risk gates.

Total 160 actual routes (40 dev, 40 validation, 80 test) / 2,303,680
native 2-ms steps (568830/575720/1159130). Additional 27 constant
command probes / 67,500 native steps; 2,371,180 total native steps.
All numeric valid, no warnings. No training or default route promotion.

Reproduce:
```bash
mkdir -p /tmp/nav_motion
python -m training_public.nav_motion_probe_v67 --cache .asset_cache --out /tmp/nav_motion/probe.json
for group in development validation test; do
  python -m training_public.nav_motion_v67 --cache .asset_cache --out /tmp/nav_motion --group "$group"
done
python -m training_public.nav_motion_audit_v69 /tmp/nav_motion
python -m unittest tests.test_nav_motion_v67 -v
```
Raw losslessly compressed route receipts, probe traces, configuration
and audit counts: `evidence/nav_motion_v67`. Release branch only.
