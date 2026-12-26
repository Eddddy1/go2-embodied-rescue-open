# v70–72: common clearance envelope and independent guard attribution

v69 corrected the low-command dead zone and reached 3/16 goals in both
lookahead arms, but most runs stalled. The map used .43 m hit inflation
while the live obstacle guard used .48 m. This batch measures the two
guard vetoes independently and tests a consistent conservative planner
margin, not a relaxed collision criterion.

## v70: diagnostic and exact reference parity

The audited tracker preserves v69 decisions for the two old arms. A
native 4-second matched run per memory mode checks exact output, trace,
and decision-count parity. At **each forward-command consideration**
the archive records grid-segment clearance, live-point clearance,
nearest observed hit distance (null if no finite hits), and lookahead
segment length. The union of vetoes equals blocked ticks; overlap is
counted once. Turning, missing path, and missing target are separate.
Record target changes, estimated odometry travel and estimated
translation during commanded pure turns, not ground-truth decisions.

## v71: planner-only variants

- Old scan / old memory: unchanged v69 .43 m map inflation.
- Scan-consistent / memory-consistent: same controller with .55 m
  Euclidean hit-centre inflation and .55 m workspace boundary (old
  boundary distance is defined by the pinned original configuration).
  The additional .07 m above the .48 m live guard is approximately the
  half-diagonal of a .10 m cell. Discretized centre distances and
  measurement uncertainty still preclude a safety guarantee.
- Memory-cost: identical .55 m hard margin plus a soft cost decaying
  from the margin to 1 m, weight 4, decay length .16 m. This is inspired
  by the [distance–safety criterion](https://rtcl.eecs.umich.edu/rtclweb/assets/publications/1987/suh1987robotpath.pdf)
  and [Nav2 inflation layer](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/core_servers/costmap_2d/costmap_plugins/inflation/).
  A new implementation for this grid, not a reproduction of the
  cited planner or of ROS 2 Nav2 itself.
- Heuristic and frozen v03 GRU retained as same-physical-interface
  comparator arms.

All candidates retain v69's .48 m live hit guard, .48 m/s forward
request, .8 rad/s pure-yaw request, same .8 m target lookahead, 38 s
time budget, .35 m physical goal, identical 72-ray noise/dropout,
start-position/yaw perturbations, PPO and risk evaluator.
No known obstacle geometry or ground-truth pose is passed to the
controller. Missing/saturated hits do not establish free space.
No training updates. Fixed parameters, fresh dev/validation/test
layout groups (8/8/16, 7 arms) and same paired robot seeds.

The additional offline grid audit checks geometric existence at
.43, .48, .50, .55 and .60 m from **true** box faces/boundaries for
interpretation only. The .55 m candidate does not have an offline
path in any staggered case; these cases remain in every arm's
denominator. A failed discrete grid path is not a proof that all
physical orientations or other continuous trajectories are impossible.
Do not lower the safety margin because of this result.

## v72: frozen independent outcomes (all attempts)

| Arm | Dev goals/8 | Val goals/8 | Test goals/16 | Test contacts | Test exits | Test falls | Test compact/U/stagger/L |
|---|---:|---:|---:|---:|---:|---:|---|
| heuristic | 4 | 4 | 8 | 0 | 4 | 0 | 4/0/0/4 |
| v03 GRU | 5 | 4 | 9 | 7 | 0 | 0 | 4/0/1/4 |
| scan old | 4 | 2 | 5 | 0 | 0 | 0 | 4/0/0/1 |
| memory old | 1 | 2 | 5 | 0 | 0 | 0 | 4/1/0/0 |
| scan consistent | 3 | 2 | 5 | 0 | 0 | 0 | 3/0/0/2 |
| memory consistent | 2 | 2 | 6 | 0 | 0 | 0 | 4/0/0/2 |
| memory cost | 4 | 4 | **9** | **0** | **0** | **0** | 4/1/0/4 |

**Memory-cost is the leading experimental candidate**: 9/16 vs
5/16 old memory on the same test layouts; it retains all five old
memory successes and adds four L-corner layouts. On the same two
L-corner validation layouts it also solved both L cases
(2/2 rather than 0/2). It matches total GRU success count while
avoiding the observed seven GRU contacts, but solves a different
set (one U instead of one staggered layout). This is improvement
in this fixed simulation cohort, not a generalized collision-risk
guarantee. Seven of 16 still time out. No main/default promotion,
because results are static level ground only, 16 independent layouts,
no dynamics transfer or rubble-course deployment evidence.

### Attribution on locked timeout episodes

| arm | checked ticks | Grid veto | Live hit veto | Both | Union/block | No path ticks |
|---|---:|---:|---:|---:|---:|---:|
| scan old | 2680 | 1210 | 1323 | 928 | 1605 | 37 |
| memory old | 3613 | 2091 | 1948 | 1263 | 2776 | 0 |
| scan consistent | 2173 | 1385 | 4 | 4 | 1385 | 403 |
| memory consistent | 2261 | 2039 | 43 | 43 | 2039 | 1077 |
| memory cost | 1004 | 925 | 5 | 5 | 925 | 1309 |

These are conditional on timeout and cohorts differ. They are not
independent frame samples or direct causal percentages. But shared
margin removes almost all live-only vetoes and makes true planner
infeasibility visible. The soft cost improves performance beyond
hard-margin-only memory (6/16 -> 9/16); the softened cost does not
relax the hard map mask or live guard.
All 16 test layouts have an offline grid path at each of .43, .48
and .50 m; at .55 m 12/16 (four staggered fail) and .60 m 10/16.
These failures stay in the denominator.

The one actual U success 72001 reached in 37.74 s and traveled
8.131 m (116 turn ticks and 262 translate ticks). The other three U
cases remain blocked, 308/304/313 grid veto ticks respectively;
each recorded just one target change. Their physical travel distances were .691/.466/.416 m, while
remaining goal distances were 3.758/3.705/3.780 m at timeout.
They are failures near launch, not near-goal failures. (Corrected
against named fields in the preserved raw v72 receipts.) Next investigate stable-target lock and heading/forward
segment disagreement with a new independent cohort (keep live guard
and hard envelope), before additional learning. Test wider course
layouts independently instead of claiming .55m circular grid
feasibility in all tight staggered cases.

224 actual route trials (56/56/112) / 3,208,820 native 2-ms
simulation steps (796680/789900/1622240); all numeric valid, zero
warnings. The four 4-second parity runs in the unit tests are not
included in these experiment totals. No learned weights.

Reproduce:
```bash
for group in development validation test; do
  python -m training_public.nav_clearance_v70 --cache .asset_cache --out /tmp/nav_clearance --group "$group"
done
python -m training_public.nav_clearance_audit_v72 /tmp/nav_clearance
python -m unittest tests.test_nav_clearance_v70 -v
```
Full native route traces, independent per-tick guard receipts,
offline radius sweep and summaries: `evidence/nav_clearance_v70`.
