# v76–78: motion throughput under a stricter observed-clearance gate

## v76: hypothesis and exact reference parity

v75 alignment unblocked actual physical U-route progress but all four
locked U cases still timed out, with remaining goal errors .986/.989/
.602/.814 m. The prior five-second flat-command probes found mean
estimated speed .279 m/s under .48 m/s command and .326 m/s under
.55 m/s command (not hardware, not rough-terrain performance). This
supports a testable throughput hypothesis; it does not establish that
more speed in complex scenes is safe or sufficient.

The reference arms are the frozen v72 memory-cost planner and v75
align-only tracker. Added diagnostics preserve exact native outcomes,
traces and decision counts for both arms in matched five-second parity
tests (separate from route experiments). The heuristic and frozen v03
GRU remain comparison arms. The formal variant is a speed-only
ablation over v72, and the same speed gate combined with v75-align.

## v77: bounded forward speed eligibility

Only an already-approved normal forward-translation command may be
changed from .48 to .55 m/s, the original high-level command cap
and previously measured flat command. Keep that frame's original yaw
command. Require target distance >= .55 m, remaining estimated goal
distance >= .65 m, heading error <= .15 rad, a clear .55 m forward
segment on the same .55 m inflated observation map, and finite
observed-hit clearance >= .60 m for this longer segment.
A saturated/no-finite-hit scan is not sufficient. Recovery turns
and blocked commands are unchanged; no escalation near goal/target.
The original .48 m live guard, .55 m hard map radius, 38 s time
limit, .35 m physical goal criterion, motion policy, ray noise/dropout
and starting perturbations remain exactly the same. No ground-truth
obstacle/pose input during navigation; true geometry is only used in
offline path feasibility audit.

The additional gate draws on the [Dynamic Window approach](https://ieeexplore.ieee.org/document/580977)
idea of selecting admissible speeds and [Coulter's path tracking](https://publications.ri.cmu.edu/storage/publications/pub_files/pub3/coulter_r_craig_1992_1/coulter_r_craig_1992_1.pdf).
This is a fixed conservative simulation test, **not** a DWA or pure
pursuit reproduction, nor a physically certified stopping-distance
calculation. A range-hit margin cannot guarantee complete free space.
We log each considered speed upgrade, individual veto reason, actual
executed request and odometry translation during the subsequent
control interval. That odometry attribution is observational and
does not prove a causal per-tick speed gain.

All parameters fixed before locked validation/test. Four scene
families, fresh 8 development/8 validation/16 test layouts, six
matched arms. No training or default promotion.

## v78: independent native evaluation

| Arm | Dev goals/8 | Val goals/8 | Test goals/16 | Test risk events | Test mean travel m |
|---|---:|---:|---:|---:|---:|
| heuristic | 4 | 4 | 8 | 3 exits | 3.804 |
| GRU | 5 | 5 | 10 | 6 contacts | 4.446 |
| v72 memory-cost | 4 | 5 | 8 | 0 | 3.852 |
| v75 align | 4 | 5 | 8 | 0 | 4.973 |
| speed | 4 | 5 | 8 | 0 | 3.873 |
| align + speed | 4 | 6 | 8 | 0 | 4.992 |

All memory-cost variants finish only the 4 compact and 4 L layouts
in locked test; all U and staggered attempts time out. No risk events
observed in any split for these four variants. No default promotion.
The strict test goal count is unchanged even though the stronger
gate actually allowed faster commands.

Actual validation seed 77005: frozen memory-cost traveled .416 m,
remaining goal error 3.912 m; alignment alone traveled 7.966 m,
remaining error .412 m (timeout); alignment plus speed executed
36 approved .55 m/s ticks and **reached in 36.62 s**, error .346 m.
Seed 77001 was retained, 37.64 -> 37.24 s. This is an actual new
validation success, not a locked test success.

Locked test U comparison:

| seed | Frozen align goal error m | Align+speed goal error m | Faster ticks (actual) | Status |
|---|---:|---:|---:|---|
| 78001 | 1.209 | .703 | 44 | timeout |
| 78005 | .911 | .748 | 39 | timeout |
| 78009 | .546 | .366 | 32 | timeout |
| 78013 | 1.110 | 1.670 | 16 | timeout |

No rounding .366 into the .35 m success gate. Three improve remaining
distance, one regresses. Across test, speed-only approved 188 upgrades
in 10/16 routes, 6.019 m associated measured odometry increments;
alignment+speed approved 284 in 12/16, 8.935 m. In alignment+speed,
the rejected opportunities were 1704 near target/goal, 556 heading,
7 extra grid; 284 accepted out of 2551 forward decisions (11.13%).
The original base-speed guarded decisions are still exercised.
This modest increase in forward throughput is insufficient for a
reproducible independent U-goal improvement. Do not further tune speed
or change goal/time criteria to chase this narrow outcome; move to
broader robustness assessment of the best frozen controllers.

192 actual native route trials (48/48/96), 2,604,930 MuJoCo 2-ms
steps (649330/650950/1304650), all numeric valid, zero warnings.
Native reference parity tests are not counted in those totals. No
learned updates or true hardware/simulation-to-real safety claim.

Reproduce:
```bash
for group in development validation test; do
  python -m training_public.nav_throughput_v76 --cache .asset_cache --out /tmp/nav_throughput --group "$group"
done
python -m unittest tests.test_nav_throughput_v76 -v
```
Full per-tick speed-gate and intervention receipts and raw native
routes: `evidence/nav_throughput_v76`.
