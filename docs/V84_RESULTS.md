# v82–84: censored range-map evidence and independent native routes

v81 extreme sensor corruption caused the formerly conservative
memory trackers to time out in 21–23/24 routes. No-path decisions
grew substantially; we now investigate one measurable source of
wrong evidence, without changing the live collision guard or
locomotion. In the original simulation 4 m is a saturated return
or dropout sentinel, but additive noise is applied before the
dropout assignment. The original occupancy map accepted readings
<3.85 m as hits. A clean sentinel perturbed downward by noise
can thus contribute a spurious occupied endpoint. This is a
hypothesis; actual native observations, not synthetic Gaussian
calculation alone, are used to measure its size and impact.

## v82: offline accounting, exact reference parity

Add an optional range observer to the original native runner;
the clean scan before corruption, noisy scan, actual dropout mask
and estimated odometry are copied to a separate observer. No clean
range, dropout labels, true pose or obstacle geometry is supplied to
the controller. The reference runner's native output and complete
tracker/speed traces are identical in a matched 5-second parity
check. Original default observer is None. The audit counts *all*
measured rays, clean sentinel, true finite hits, true near (<3m)
hits and accepted hits under both threshold rules on that same
scan. Sampled clean/noisy/dropout frame receipts preserve the actual
corruption. No extra ray casting is performed by the observer;
do not count these as added physics steps.

## v83: map-only variants

- Frozen v78 alignment+speed with unchanged original map update.
- Censor: occupancy update treats readings >=3.68m as ambiguous
  (4m minus four times the extreme .08m noise standard deviation).
  The existing ambiguous-beam short free carve remains for this
  ablation.
- Censor+unknown: same hit censoring, but no free-space carve for
  ambiguous rays. Finite accepted hits and their preceding free
  measurements use the original update scoring. Unknown remains
  unknown rather than certified free.

Both variants affect *only* map updates, not the original noisy
scan supplied to the v78 live collision and speed gates.
Same hard map inflation .55m, live hit margin .48m, commands
and prior guards, frozen PPO, .35m physical goal, 38s budget and
same actual sensor/odom interface. References:
[Elfes, 1989](https://ieeexplore.ieee.org/document/30720/),
[Thrun, Burgard and Fox, Probabilistic Robotics](https://mitpress.mit.edu/9780262201629/probabilistic-robotics/),
range-beam models explicitly account for max-range readings; this
limited censoring rule is not a reproduction of their probabilistic
measurement model and not a certified detection strategy.

Every 20th controller tick plus the first two, sample the occupied
grid-cell locations. After the rollout, and only for offline
interpretation, compare their estimated map coordinates to true
static rectangle geometry. Count occupied samples >.20m from any
rectangle as a **far-cell proxy**; this can include ray/pose/grid
error and is not a measurement-level false-positive label.
Retain all native failures. Use fresh development 82000–07,
validation 83000–07, test 84000–15 plus separate four
new shorter stagger controls 84102/6/10/14 (half-length .40m)
to assess whether the .55m circular mask has a feasible path.
Do not discard old stagger layouts or conflate additional easier
geometry with progress. Nominal and extreme corruption use the
same paired layout+1200 robot seed. No training, no default promotion.

## v84: independent results

| Domain | Arm | Dev goals/8 | Val goals/8 | Test goals/20 | Test observed risk events |
|---|---|---:|---:|---:|---:|
| nominal | frozen | 5 | 4 | 14 | 0 |
| nominal | censor | 5 | 4 | 14 | 0 |
| nominal | censor+unknown | 4 | 4 | 12 | 0 |
| extreme | frozen | 2 | 0 | 3 | 0 |
| extreme | censor | 4 | 4 | **12** | 0 |
| extreme | censor+unknown | 4 | 4 | 12 | 0 |

The censor-only arm retains every nominal success (and outcomes
match the frozen baseline in all nominal groups). It retains all 3
frozen extreme successes and adds 9 independent matched test
layouts: four compact, one L and four separate feasible stagger
controls. Original 16-layout subset: 3/16 -> 8/16 in extreme,
10/16 -> 10/16 nominal. New .40m stagger controls are 4/4
offline feasible at .55m and 4/4 nominal for all arms; extreme
frozen 0/4 -> censor 4/4. The original four narrow stagger cases
remain infeasible at this discrete radius and timeout for all arms.
All four U still timeout in extreme, while two nominal U succeed
with frozen and censor, lost with censor+unknown. Choose censor
as leading experimental arm; do not promote the extra free-carving
change. No default promotion or true machine safety inference.

### Measured mechanism, not just success count

On the frozen extreme test arm's **same native scans**:

- 527,112 rays, 405,889 clean saturation sentinels.
- Original threshold would accept 9,890 of those sentinels as
  occupied hits; new threshold accepts only 9 (99.91% reduction).
- The accepted 96,872 non-sentinel hits and 96,527 near hits are
  identical under the two thresholds on those same scans.
- Actual censor arm, over its own resulting (shorter) trajectories:
  424,512 rays, 321,388 clean sentinels, 7,806 old-threshold vs 7
  new-threshold accepts; retained true-hit count 82,464/82,464.
  This is actual corruption and acceptance, not a theoretical
  Gaussian draw estimate.

| Extreme test arm | Sampled occupied cell occurrences | Far-cell proxy (> .20m) | No-path ticks |
|---|---:|---:|---:|
| frozen | 40,544 | 4,474 (11.04%) | 4,972 |
| censor | 32,474 | 27 (.08%) | 1,492 |
| censor+unknown | 33,776 | 19 (.06%) | 1,492 |

The per-scan counterfactual on identical frozen scans directly
demonstrates the measurement aliasing. Spatial cell and no-path
counts are across differing closed-loop trajectories, correlated,
and not independent observations; they are supporting mechanism
evidence. They do not constitute a causal per-pixel safety claim.
In nominal, this sentinel acceptance was zero and the censor-only
native results were exactly retained; removing ambiguous clearing
caused nominal U regression, so keep it diagnostic for now rather
than combining speculative fixes.

**216 native route trials** (48 development / 48 validation /
120 test); 3,390,610 original MuJoCo 2-ms substeps
(775330 / 784000 / 1831280), all numeric valid and zero warnings.
The observer counted 4,885,632 ray returns on these embedded
navigation scans (1,117,080 / 1,129,608 / 2,638,944), **not**
additional ray casts or additional dynamics. Separate parity test
excluded. No learned update, no real deployment.
A real useful improvement is now established in this test cohort;
next verify combined odometry drift, sensor levels and geometry
transfer with censor frozen, while checking that no new unsafe
routes occur before considering a broader release or teacher.

Reproduce:
```bash
for group in development validation test; do
  python -m training_public.nav_censor_v82 --cache .asset_cache --out /tmp/nav_censor --group "$group"
done
python -m unittest tests.test_nav_censor_v82 -v
```
Per-domain compressed route receipts, sampled raw clean/noisy
ranges and grid cell records, and exact aggregate counts:
`evidence/nav_censor_v82`.
