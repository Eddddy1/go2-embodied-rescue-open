# v88–90: measured local scan registration under odometry stress

## v88: observation-only pose correction
v87 reproduced the range censoring improvement, but injected pose drift
caused false estimated arrival. A rolling map without localization would
not fix the world-frame goal. We test bounded local scan registration
rather than relaxing the guard or true goal radius. Inspired by
[Censi, point-to-line ICP, ICRA 2008](https://censi.science/pub/research/2008-icra-plicp.pdf);
this implementation is one regularized linearized update with robust
weights, not a reproduction of the paper's exact minimization or SLAM.

Both arms use the frozen v84 censor-only navigation tracker and frozen
45D locomotion policy. Before registration, the v85 drift wrapper
injects scale/yaw drift in the estimate for both arms. The localizer
receives only that estimated pose and the actual noisy 72-beam scan.
It has no simulator truth, clean scan, original uncorrupted odometry
or injection parameters. In the registered arm, propagate the measured
XY delta rotated by the difference between corrected and raw-estimate
heading, and propagate measured yaw delta. Initial pose is unchanged.
Every 10 controller ticks (1 s), form adjacent finite-return segments
with <3.68 m range and .045–.35 m endpoint gap, using the existing
sensor extrinsic. Keep three prior keyframes in their corrected estimated
world coordinates. Compare actual current scan points with nearest
finite segments, excluding endpoint-only projections and matches
farther than .22 m. Require at least 12 correspondences and a
well-conditioned 3x3 weighted Hessian (minimum eigenvalue .035,
condition <=60), Huber .06 m, prior weight .08 and gain .65.
Reject rms >.12 m, corrections >.08 m/.04 rad, or improvement
<.001 m. Rejected matches preserve propagated motion; they do
not clear accumulated correction. Reference keyframes are not
retroactively adjusted, and previously built occupancy evidence is
not reprojected when the local pose changes. This is intentionally
a limited local registration test, not full graph-optimized localization.
The disabled localizer passes through exact input pose and yaw.

A separate offline observer independently records the original
unperturbed integrated pose for post-run comparison, not physical
ground truth. Full per-controller-tick input and corrected estimated
poses and original estimates are archived, along with every match
attempt, rejection/acceptance and actual applied correction. True
physical outcome remains the original native goal/contact/fall/bounds
gate. Unit tests exercise a synthetic rectangular geometry and a
degenerate empty scan, plus archived native receipts.

## v89: matched native experiment
Parameters are fixed before the fresh development and independent test
groups (no post-test tuning). 8 development layouts 88000–07,
20 test layouts 90000–15 plus 90102/6/10/14 shorter .40 m stagger
controls, four families + separately reported control in test.
Each group has four paired domains nominal/extreme range corruption
(.025m/2.5%, .08m/20%) with/without the same synthetic odometry drift
used in v87. Layout and robot seeds match for both arms. All native
attempts are retained. No change to .55 m map and .48 m live guards,
38 s duration, .35 m physical goal, low-level policy, or simulation
dynamics. No training, no new real-robot or safety claim.

```bash
python -m training_public.nav_register_v88 --cache .asset_cache --out evidence/nav_register_v88 --group development
python -m training_public.nav_register_v88 --cache .asset_cache --out evidence/nav_register_v88 --group test
python -m unittest discover -s tests -p 'test_nav_register_v88.py' -v
```

## v90: independent results

| Domain | Dev frozen / registered (of 8) | Test frozen / registered (of 20) | Test paired wins / losses |
|---|---:|---:|---:|
| Nominal | 5 / 4 | 15 / 15 | 0 / 0 |
| Extreme | 3 / 4 | 12 / 12 | 0 / 0 |
| Nominal + drift | 0 / 0 | 1 / 2 | 1 / 0 |
| Extreme + drift | 0 / 0 | 0 / 0 | 0 / 0 |

All arms in both groups had zero observed contact, falls, exits
and numeric warnings. 64 development attempts (1,117,610 native
2ms steps) plus 160 test attempts (2,657,240 native 2ms steps):
224 attempts and 3,774,850 steps total. No training updates.
The test-only improvement is one additional nominal-drift L route
90003, keeping the one prior shorter stagger success. No extreme-drift
route succeeds. Nominal and extreme no-drift test successes are
identical by layout, but the development nominal arm loses U88005.

On the **same registered nominal-drift trajectories**, mean final
XY difference relative to unperturbed integrated odometry decreases
.5454→.4699m; final mean absolute yaw difference .3654→.3221rad.
Extreme-drift .4782→.4640m, yaw .3790→.3592rad. These are not
physical ground truth localization errors or paired-controller
comparisons; the raw/corrected values are on identical registered runs.
The candidate itself introduces .0194/.0370m mean terminal
XY difference in nominal/extreme no-drift domains relative to original
odometry. Correcting to original odometry is neither the algorithm
nor a guarantee of correct pose.

The nominal-drift candidate accepts 163 of 714 non-initial
registration attempts, rejects 343 for few scan points and 80 for
few segment correspondences (423 total, 59.2%). In extreme drift
it accepts 148 of 740 while 384 + 167 (551, 74.5%) fail the
point/correspondence gate. Other rejection reasons are separately
archived. Many attempts lack enough measured geometry; it is not
evidence that relaxing the gates would help. Estimated goal stops
still occur in 12/18 nominal-drift candidate timeouts (frozen 11/19)
and 11/20 extreme-drift timeouts in both arms. The no-path counts
increase 1287→1427 and 1423→1783; these trajectory-dependent ticks
are not independent observations. The corrected pose alone does
not restore liveness or sufficiently fix the global goal.

**Decision:** do not promote local scan registration. v84's sensor
censoring and v87's repeated extreme no-drift improvement remain
the strongest navigation evidence. Sparse 72-beam observations have
limited geometric support in these scenes; a future controlled
higher-density localization-only scan ablation may determine whether
geometry availability limits this exact correction mechanism.
Additional virtual sensing would change the input contract and must
be explicitly distinguished from the existing 72-beam navigation
pipeline. No claim of Go2 real-world sensor fidelity.
