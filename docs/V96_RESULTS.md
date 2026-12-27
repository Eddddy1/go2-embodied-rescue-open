# v94–96: observable-subspace registration and physical pose audit

## v94. Mechanism selection based on prior research
v93 made raw point availability much better in the auxiliary 360-beam
virtual scan, but the extreme drift group still showed 396/715
degenerate-match rejections and 2/20 physical goals. Rejecting an entire
SE(2) update when only some directions are weak can throw away useful
measured geometry. Prior work motivates testing partial updates:
- [Zhang, Kaess & Singh, ICRA 2016](https://www.cs.cmu.edu/~kaess/pub/Zhang16icra.html)
  separates poorly constrained state directions from estimable directions.
- [X-ICP, Tuna et al.](https://arxiv.org/abs/2211.16335) uses localizability
  analysis and controlled updates/unchanged weak directions.
- [LION, Tagliabue et al.](https://arxiv.org/abs/2102.03443) provides a
  separate example of geometric observability and inertial fusion.
This is a narrow, native SE(2) ablation inspired by those ideas, not a
reproduction of their 6-DoF or lidar-inertial estimator, loop closure,
covariance, or hardware results.

## v95. Mechanism and predeclared decision gate
Keep the v88 robust point-to-line linearization, actual 360-beam
localization-only scans, reference keyframes, correspondence geometry,
Huber weighting, prior weight, gain, update bounds and residual reduction
gate. Given H = J' W J / n and g = J' W r / n, calculate eigenpairs
and retain eigenvalues >= max(.035, lambda_max/60), the original
full-rank acceptance thresholds. If E contains the retained vectors,
solve delta = -.65 E (diag(lambda) + .08 I)^(-1) E' g for rank 1–2.
The rank-3 case uses the original regularized solve; rank zero rejects.
No correction is made in the excluded eigenspace. Keep the same physical
translation/yaw limits and require actual residual reduction on the
same fixed correspondences. The eigenspace mixes translation and rotation
in the original fixed coordinate scaling; it is a local numerical
localizability proxy, NOT calibrated pose uncertainty.

A synthetic wall unit check verifies the tangent remains untouched
while normal and yaw correction reduce the actual residual. The old
full-rank check rejects the same wall match. The native runner adds a
separate optional **diagnostic-only**, copy-based physical pose observer.
Each 100 ms actual body XY/yaw is recorded, then compared with received
and corrected estimates *after* the route terminates. Physical truth
is never supplied to registration, raw scan processing or decision
callbacks; optional observer on/off is tested for native parity.
This audit resolves the previous ambiguity between error relative
to original odometry and actual simulated physical pose.

Actual closed-loop comparison: frozen v84 censor, v93 all-or-none
registered360, and projected360. All arms receive the same original
72-beam navigation scan and separately cast the same type of auxiliary
virtual scan. Auxiliary data is used only by the localization arms.
All prior guards, 38 s budget, .35 m physical goal, robot policy,
sensor uncertainty and synthetic scale/yaw drift remain unchanged.
Fresh development 94000–07; locked test 96000–15 and short-stagger
controls 96102/6/10/14. Four domains and three paired arms. All attempts
retained; no training, oracle-based control, or real-robot claims.
The candidate must preserve existing nominal and extreme-no-drift
successes, improve true-goal counts in both drift conditions (at least
two additional successes per 20 relative to frozen), avoid risk
regression, and show actual physical pose improvements to be considered
for future default promotion. No tuning on independent test.

```bash
python -m training_public.nav_observable_v94 --cache .asset_cache --out evidence/nav_observable_v94 --group development
python -m training_public.nav_observable_v94 --cache .asset_cache --out evidence/nav_observable_v94 --group test
python -m unittest discover -s tests -p 'test_nav_observable_v94.py' -v
```

## v96. Independent results

| Domain | Dev frozen / full / projected (of 8) | Test frozen / full / projected (of 20) |
|---|---:|---:|
| Nominal | 4 / 4 / 4 | 13 / 13 / 13 |
| Extreme range-only | 4 / 4 / 4 | 12 / 12 / 12 |
| Nominal + drift | 0 / 1 / 1 | 1 / 2 / 3 |
| Extreme + drift | 0 / 0 / 0 | 1 / 1 / 1 |

The full test preserves all old no-drift successes, and the projected
arm retains the nominal-drift baseline success plus compact96000
and L96007 (full registration only L96007). All three extreme-drift
arms retain just the same feasible short-stagger success. No original
narrow stagger route completes. All 336 runs (96 dev / 240 test)
complete with valid numeric state and zero warnings, obstacle contacts,
falls or exits. 1,659,600 + 3,979,150 = **5,638,750** actual
2ms native dynamics steps. Auxiliary sensing adds 959,616 + 2,303,424 =
**3,263,040** actual additional ray queries, 11,330 frames,
reported separately. No training gradients.

### Actual physical localization (not original-odometry proxy)

Mean terminal XY error at the final control sample in metres;
mean absolute yaw error in radians:

| Test domain | Frozen XY / yaw | Full 360 XY / yaw | Projected 360 XY / yaw |
|---|---:|---:|---:|
| Nominal | .0187 / .0087 | .0195 / .0091 | .0198 / .0089 |
| Extreme | .0191 / .0094 | .0193 / .0101 | .0263 / .0112 |
| Nominal + drift | .4179 / .3707 | .3835 / .3115 | .3910 / .2893 |
| Extreme + drift | .4903 / .3712 | .4868 / .3494 | .4697 / .3386 |

The last sample is not necessarily the terminal physical timestamp
because the controller is sampled at 100ms. These across-arm averages
are on different trajectories, not isolated causal pose comparisons.
On the **same projected trajectory**, comparing its received estimate
to its corrected estimate against the same physical truth, nominal
drift terminal XY .4366→.3910m, mean-over-route .1959→.1796m,
terminal yaw .3565→.2893rad; extreme drift terminal XY .4988→.4697m,
mean-over-route .2164→.2064m, terminal yaw .3720→.3386rad.
No-drift extreme correction worsens actual terminal error from
.0194→.0263m on the same projected trajectory. A small residual
improvement does not imply better physical localization.

In nominal drift, 397 updates accepted vs 284 full, including 110
rank-2 and one rank-1 corrections. In extreme drift, 223 accepted vs
111 full, including 113 rank-2. The original extreme full arm rejects
379 for degeneracy; the projected arm instead measures rank-2 on
365 and rank-1 on five evaluations, with no rank-zero rejections.
Only 113 rank-2 updates actually pass all other gates. Thus partial
updates recover usable directions, but not global consistency or
reliable physical arrival. Nominal-drift estimated-stop timeouts
8/19→7/17; extreme drift remains 8/19. Extreme-drift no-path decisions
1534→1663, trajectory-dependent and not independent outcomes.

**Decision:** the predeclared gate fails: no extreme-drift goal gain.
Do not promote. Preserve the independent range-only v84/v87
improvement, and preserve this instrumentation for future physical
pose evaluation. Do not relax the goal radius or collision guard.
The next useful localization mechanism is a genuinely independent
state estimator / global constraint, not another iteration of local
scan matching thresholds. The other research priority is physical
rough-terrain tracking: use the four-factor separation in
[Yumu Wang, 2026](https://arxiv.org/abs/2612.40820) to distinguish
measured joint tracking errors, support/contact feasibility, action
selection and capability retention. On fresh controlled physical
terrain runs, compare a frozen policy under known actuation degradation
against bounded tracking-error compensation and unperturbed retention,
logging actual controller targets, joint error, contact and full-route
success before deciding whether training is justified. This next
physical experiment is a recommendation, not a completed result.
