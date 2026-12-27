# v91–93: auxiliary scan density and localization observability

## v91 — controlled sensor ablation
v90's 72-beam registration frequently rejected scans because too
few measured points or valid segment correspondences were available.
Test whether additional actual simulated measurements improve this
specific local estimator, without changing navigation's original
72-beam interface. Point-to-line registration is inspired by
[Censi, ICRA 2008](https://censi.science/pub/research/2008-icra-plicp.pdf);
this is not a reproduction of PLICP or a full SLAM system.

The native raycaster optionally evaluates specified angles; the
default 72-ray path is identical. Every 1 s, the runner measures 288
extra directions with actual MuJoCo ray queries at the same sensor
origin/range. The original 72 noisy returns are reused at every fifth
angle of a 360-length array. The 288 extra returns receive independent
noise/dropout draws with a fixed independent RNG per robot seed,
so original 72 beam RNG and measurements are not changed. Only the
extra noisy scan copy is delivered to a localization callback; no
physical pose, ray truth or original odometry is available to it.
Every arm measures the same auxiliary scan; only registered360 uses
it for registration at that tick. Frozen and registered72 ignore
the auxiliary scan. All three still use only the original scan for
the occupancy map, live guard and speed decisions, and the received
pose estimate (corrected or not). The frozen v84 censor tracker and
the v88 registration parameters, including minimum segment length,
correspondence and conditioning thresholds, remain unchanged.
This is a changed **virtual localization sensor contract**; not a
claim about the real Go2 sensor's range/density/noise or deployment.

Native parity checks compare auxiliary enabled/disabled with frozen
and registered72 control on a matched 5s native run, including
pose receipts and tracker trace; identical outcomes and control
receipts are required. A separate unit check ensures 360 beams
never enter original navigation. Every actual auxiliary scan
records 288 additional ray casts, finite count at both densities,
and a SHA256 of its measured float64 values; every 10s also
stores the measured array. No added physics steps are counted
for the extra rays. The existing independent observer logs original
integrated odometry for offline comparison only, not true pose.

## v92 — locked protocol
Fixed before fresh evaluation: 8 development layouts 91000–07,
20 independent test layouts 93000–15 plus four shorter stagger
controls 93102/6/10/14. Four matched sensor/drift domains, three
arms; entire layout family denominators retained. The true physical
goal radius .35 m, 38s, .55m hard map inflation and .48m live
range guard, existing 45D low-level frozen policy and physical
dynamics are unchanged. No new learning or weight changes.
Each run includes actual native step count, observed risk and
terminal status, pose receipt, correspondence/acceptance diagnostics,
auxiliary measurement counts and map summary.

```bash
python -m training_public.nav_dense_v91 --cache .asset_cache --out evidence/nav_dense_v91 --group development
python -m training_public.nav_dense_v91 --cache .asset_cache --out evidence/nav_dense_v91 --group test
python -m unittest discover -s tests -p 'test_nav_dense_v91.py' -v
```

## v93 — independent results

| Domain | Dev frozen / 72 / 360 (of 8) | Test frozen / 72 / 360 (of 20) |
|---|---:|---:|
| Nominal | 4 / 4 / 4 | 15 / 15 / 14 |
| Extreme | 4 / 4 / 4 | 13 / 12 / 12 |
| Nominal + drift | 1 / 1 / 1 | 2 / 2 / 3 |
| Extreme + drift | 0 / 0 / 1 | 2 / 2 / 2 |

All 336 attempts complete (96 development + 240 test), valid numeric
state and zero MuJoCo warnings and observed contacts/falls/exits.
Actual native steps: 1,653,090 development + 3,940,670 test =
**5,593,760 native 2 ms steps**. Additional measured ray queries:
955,872 + 2,282,976 = **3,238,848** (11,246 auxiliary frames
each with 288 extra casts). These are separate from dynamics.
No training updates. Both no-drift registration arms lose extreme
U93005, and the dense arm also loses it in nominal. Dense retains
both nominal-drift baseline successes and adds L93015, but gains
no extreme-drift test successes; its development extreme-drift gain
L91007 does not transfer. All four original narrow stagger routes
remain in denominators; no actual original stagger goal is reached.

Higher measured point counts address the original missing support
mechanism, but not degeneracy. In nominal-drift test, reg72 rejects
427/712 noninitial attempts for few points/correspondences; reg360
only 3/702. Accepted 174/712→289/702, yet dense degeneracy is
235/702. In extreme-drift test, few points/correspondences
541/715→17/715, but degeneracy 1/715→396/715 and accepted
139/715→102/715. More observed points on similar walls do not
necessarily constrain all pose directions. Dense extreme-drift
mean terminal XY difference to original integrated odometry on
same dense trajectories .4731→.4577m; yaw .3658→.3455rad.
Nominal drift dense .4903→.4553m, yaw .3596→.3066rad.
These are relative to original unperturbed estimate, not localization
ground truth. In extreme drift both original arms stop at estimated
goal in 10/18 timeouts; dense 11/18. No meaningful full-domain
recovery. Remaining map/goal drift is still a system-level blocker.

**Decision:** no default promotion. Dense virtual scan availability
changes the diagnostic bottleneck, not the practical result:
registration needs geometrically diverse, stable reference structure
and global consistency; more beams alone cannot resolve accumulated
world-frame pose error. Preserve v84/v87 range-only findings,
stop incremental tuning of this local registration mechanism, and
advise an independently validated localization architecture (e.g.
LIO/SLAM with loop closure in a measured environment), plus native
rough-terrain locomotion before any real deployment.

## Demonstration replay (not a new test sample)
A selected earlier independent v87 extreme/no-added-drift U layout
85001, robot seed 86201, was rerun natively with rendering enabled.
Both replay outcomes exactly equal the archived source metrics:
frozen timeout at 38 s, physical error 3.622m, travel 4.291m;
censor reaches at 37.18 s, physical error .349m, travel 7.919m.
These are two **replays**, 37,590 extra native physics steps,
not additional independent trials or training. Both are numerically
valid with no warnings. Native video is combined side-by-side at
25 fps (950 frames, 38s, 1280×448), final successful frame held for
alignment. No audio. The video and exact numeric receipt:
[matched native replay](../evidence/nav_v93_replay/matched_range_replay.mp4)
and [receipt](../evidence/nav_v93_replay/replay_receipt.json).

Generate the two source clips with:
```bash
MUJOCO_GL=egl python -m training_public.nav_v93_replay --cache .asset_cache --out /tmp/v93replay
```
The selected example illustrates, but does not replace,
the two independent range-only cohorts.
