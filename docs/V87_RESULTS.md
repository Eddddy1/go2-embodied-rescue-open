# v85–87: frozen range censoring under synthetic pose drift

## v85: independent stress protocol and pose receipt

v84 identified ambiguous max-range returns as a major source of
false occupied map evidence. This batch tests transfer, not another
threshold search. Both the original v78 tracker and v84 censor-only
tracker are frozen. The 20 new layouts (85000–15, plus shorter
stagger controls 85102/106/110/114) are independent of v84, with
four examples of each of compact, U, stagger, L, and feasible-stagger
control. All attempts remain in their original families. Offline
true-box feasibility is for interpretation only.

The four paired domains are nominal range noise (.025 m/2.5% dropout),
extreme (.08 m/20%), and each with synthetic odometry drift. Identical
layout and robot seeds are used across both arms and all domains;
different trajectories produce different later range observations.
A navigation wrapper receives only the existing measured velocity-
integrated odometry estimate, never physical position or true map.
At the first 100 ms controller tick it leaves position and yaw
unchanged. Then for drift-enabled arms, the wrapper integrates
successive estimated XY increments after multiplying by 1.02 and
rotating by a yaw bias that grows at +/- .010 rad/s. The drift sign
is balanced within each four-layout family and shared by both arms.
The supplied yaw is wrapped. The original unperturbed estimated-
pose heuristic proposal is discarded (the frozen trackers ignore it).
For disabled drift, every value passes through unchanged;
both frozen variants pass exact 5 s native parity against the
unwrapped reference, including tracker and speed traces.
Unit tests verify first-tick identity, signed drift arithmetic and
the paired archive. The full pose receipt is recorded per controller
tick. Reported injected offsets are relative to existing odometry,
not ground truth error; final base navigation odometry error remains
the original unperturbed estimate's error.

This controlled perturbation is motivated by systematic dead-reckoning
scale and angle error, e.g.
[Borenstein and Feng, 1996](https://ieeexplore.ieee.org/abstract/document/544770/)
and [Elfes, 1989](https://ieeexplore.ieee.org/document/30720/).
The former concerns wheeled robots; we do not claim its calibration
procedure, physical error statistics, or the full occupancy model
have been reproduced on Go2.

## v86: paired archive

Same 45D frozen locomotion policy, 72 native range measurements,
unmodified raw live guard (.48 m) and hard map inflation (.55 m),
38 s, physical goal tolerance .35 m. No model training, checkpoint
editing, truth feedback or new default. The injected drift changes
estimated pose used by the map and goal planner, not physical
dynamics or true endpoint success. Same conservative guards cannot
guarantee safety with inaccurate map coordinates.

Each run records original native outcome, physics receipts, full
estimated pose error trace, executed decision counts, path failures
and map sample locations. As before, occupied cells farther than
.20 m from true rectangles are an offline proxy, not independent
false-positive measurements. All raw receipts are reproducible:
```bash
python -m training_public.nav_drift_v85 --cache .asset_cache \
  --out evidence/nav_drift_v85 --workers 6
python -m unittest discover -s tests -p 'test_nav_drift_v85.py' -v
```

## v87: independent results

| Domain | Frozen goals/20 | Censor goals/20 | Matched wins/losses | Observed contact/fall/exit (both) |
|---|---:|---:|---:|---:|
| Nominal | 14 | 14 | 0/0 | 0 |
| Extreme | 3 | 14 | 11/0 | 0 |
| Nominal + drift | 3 | 3 | 0/0 | 0 |
| Extreme + drift | 1 | 2 | 1/0 | 0 |

All 160 attempts reached a terminal outcome with valid numerics and
zero MuJoCo warnings. Native dynamics: 2,695,680 actual 2 ms steps.
The four short stagger controls remain separate from the four
original .55 m circle-grid-infeasible stagger layouts. Sixteen
of the twenty layouts have a path under the offline .55 m grid
approximation, in all arms. There are no replacements or removed failures.

The no-drift extreme improvement transfers: all three baseline
successes survive and eleven matched layouts become successful.
Both arms have 14/20 nominal success (including two U).
Censor's extreme results also have 4/4 compact, 4/4 L, 2/4 U
and 4/4 shorter stagger. Extreme no-path decision counts decrease
4769→1481, far-cell proxy 5182/41272 (12.56%)→29/32903 (0.088%).
These cell/tick counts are trajectory-dependent, not independent trials.

With injected drift, the improvement in map consistency alone
does not recover route success. Nominal censor falls to 3/20;
extreme censor 2/20, despite no-path decisions 4864→1504
relative to its matched extreme-drift frozen arm. Endpoint
injected XY offset in extreme-drift censor averages .468 m,
peak across runs 1.113 m, and mean absolute terminal injected
yaw bias .363 rad, versus .179 m/.615 m/.371 rad in frozen
(longer motion changes the distance error; neither is ground truth).
The nominal drift arms are exactly equal, mean .483 m terminal
offset, up to 1.148 m peak, mean .358 rad terminal yaw bias.

Nine of seventeen nominal-drift censor timeouts and nine of
eighteen extreme-drift censor timeouts actually issue estimated-
goal stop commands. Extreme-drift examples 85110 (.555 m
physical remaining after 180 stop ticks), 85004 (.421 m,
162 stop ticks), and 85001 (1.328 m, 26 stop ticks) illustrate
that estimated arrival and actual arrival disagree. Do not count
them as successes or claim all failures are due to localization.
No new risks observed in this protocol is not a safety certificate.

**Decision:** retain the range-only improvement as an experimentally
supported candidate, but do not merge into main or claim robustness
to pose drift. The next experiment should test observed scan
registration/corrected odometry (bounded, reject uncertain matches),
using only prior/current sensor observations and existing estimated
motion; do not change the physical success or collision threshold.
A rolling local map alone cannot fix an erroneous global goal.
