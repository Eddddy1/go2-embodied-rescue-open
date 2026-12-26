# v73–75: bounded stall recovery for observed-map navigation

## v73: independent attribution and reference parity

The v72 leading memory-cost tracker has a .55 m hard map inflation
and .48 m live hit clearance, with a soft distance cost. It completed
9/16 independent static layouts with no observed risk events, but
all four staggered layouts and three U layouts failed. The preserved
raw v72 U failures 72005/72009/72013 traveled .691/.466/.416 m
and remained 3.758/3.705/3.780 m from the goal. The v72 text has
been corrected: previous summary transposed travel and goal distance.
The successful U route 72001 traveled 8.131 m in 37.74 s.
The v72 result counts are unchanged.

This batch logs independent grid/live guard outcomes, the direction
toward the current target, whether the same-length target-direction
segment is grid/live clear, and a separate measured turn feasibility
check. An old-reference tracker with telemetry only is tested against
the v72 tracker with exact matched native outputs and traces.
The true scene geometry is used only for offline geometric feasibility,
not runtime control. No ground-truth pose, obstacle locations, or
learned policy updates.

## v74: matched recovery interventions

- Frozen memory-cost: no recovery.
- Reselect-only: after 10 consecutive blocked ticks (1 s) with
  estimated displacement within .035 m, search existing planned
  path points .25–.8 m away, differing from the old target by at
  least .12 m, with actual LOS and grid/live checks. Choose the
  path-progress-favored feasible target; pause on the reselection
  tick. Reattempt after a 1 s cooldown. No extra forward command
  bypasses the original tracker.
- Align-only: if actual-forward check is blocked but the target
  direction meets the same grid and live guard, correct heading
  at the existing bounded .8 rad/s only when heading error is
  at least .055 rad and measured turn margin is at least .60 m.
  At most 8 consecutive extra alignment ticks before stopping
  or normal motion. Require the current map cell and real detected
  range-hit clearance, rather than declaring an all-saturated scan
  clear. Do not treat pure yaw as stationary.
- Combined: both interventions, with the same limits.
- Original heuristic and frozen v03 GRU remain comparison arms.

The planner and forward guards remain unchanged (.55 m grid and
.48 m live hit), .48 m/s requested forward, .8 rad/s requested yaw,
38 s, .35 m physical goal criterion, same 72 noisy/dropout measured
ray readings, odometry, perturbation settings, and frozen locomotion.
A recovery-selected target turn is vetoed if the measured turn
margin is unavailable or fails. The inherited ordinary turns remain
unchanged. Range or discrete-grid checks are not safety certification.
Archive separates original tracker decisions from executed command
overrides and counts alignment translation separately.

The approach draws on the [progress checker](https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/core_servers/controller_server/controller_server_plugins/pose_progress_checker/)
idea and [Borenstein and Koren's VFH directional obstacle avoidance](https://public.websites.umich.edu/~ykoren/uploads/The_Vector_Field_HistogramuFast_Obstacle_Avoidance.pdf),
not a reproduction of either algorithm. All controller thresholds
fixed before locked independent validation/test; no reduced obstacle
margin and no changed terrain or timeout to gain artificial success.

## v75: locked independent results

| Arm | Dev goals/8 | Val goals/8 | Test goals/16 | Test risk events | Test mean travel m |
|---|---:|---:|---:|---:|---:|
| heuristic | 4 | 4 | 8 | 2 exits | 3.835 |
| frozen GRU | 5 | 6 | 11 | 5 contacts | 4.446 |
| frozen memory-cost | 4 | 4 | 8 | 0 | 3.887 |
| reselect | 4 | 4 | 8 | 0 | 4.697 |
| align | 4 | 4 | 8 | 0 | 5.042 |
| combined | 4 | 4 | 8 | 0 | 5.042 |

All four memory-cost-based arms reached the same compact and L
layouts (4/4 each). All four U and four staggered layouts remained
failures. No falls, collisions or exits for these arms in any group.
Interventions do not increase the strict goal count.

However, **align corrected the actual blocked-heading mechanism**:
on locked timeout runs frozen memory-cost had 772 blocked ticks,
all with clear target-direction grid/live segments and 628 with
adequate measured turn margins. Align executed 13 actual bounded
turns, leaving only 2 blocked ticks across its timeout episodes.
Reselect made 19 attempts, 4 real target changes, 10 recovery-turn
vetoes; 196 blocked ticks remained. Combined exactly matched
alignment's actual motion in this cohort. The timeout group includes
the same eight layouts in each arm, not independent tick samples.
The unchanged .55 m infeasible staggered group contributes 1288
no-path ticks in each arm.

Named native receipt fields, locked U layouts:

| U layout | Frozen travel m | Align travel m | Frozen remaining goal error m | Align remaining error m |
|---|---:|---:|---:|---:|
| 75001 | .536 | 7.480 | 3.787 | .986 |
| 75005 | 7.712 | 7.712 | .989 | .989 |
| 75009 | 3.466 | 7.953 | 4.528 | .602 |
| 75013 | .518 | 7.573 | 3.708 | .814 |

No rounding these errors into goals: all exceed the unmodified
.35 m threshold. The 1.16 m mean overall travel increase and reduced
remaining U distance show real progress rather than new full-route
success. A limited number of physically executed yaw corrections
made the previously stuck controller move, but available route time
is now a plausible additional bottleneck. It is not established that
raising speed would achieve success or maintain collision performance.

Development 73001 actual one alignment at tick 80: .536 -> 7.690 m
travel, 3.786 -> .984 m remaining error. One held reselection at tick
89 traveled 7.438 m, 1.200 m remaining. Neither reached.
Validation: actual 13 alignment turns, with 8 residual blocked ticks
over all timeout episodes compared with 302 frozen blocked ticks.
Again goal count unchanged.

192 true native routes (48 dev/48 validation/96 test) / 2,647,180
2-ms MuJoCo calls (649820/668850/1328510). All numeric valid, no
warnings. Separate reference parity unit tests excluded. No training
and no default promotion. Freeze v72 and v75-align as comparators.
If subsequent experiments address throughput, use the existing
verified nominal .55 m/s maximum, stronger measured clearance and
a longer checked segment, without extending 38 s or relaxing margins;
evaluate on new independent seeds. If this does not improve goal
completion without risks, retain v72/v75 and move to robustness
evaluation. Do not represent this as hardware or rubble validation.

Reproduce:
```bash
for group in development validation test; do
  python -m training_public.nav_stall_v73 --cache .asset_cache --out /tmp/nav_stall --group "$group"
done
python -m unittest tests.test_nav_stall_v73 -v
```
Full per-tick guard receipts, command intervention traces, runtime
reports and preserved raw outcomes: `evidence/nav_stall_v73`.
