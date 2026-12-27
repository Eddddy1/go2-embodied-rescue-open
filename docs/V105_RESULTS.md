# v103–105: Native first-obstacle overlap response and predictive screening

**Status: experimental diagnostics, no controller promotion.** Parent experiment:
`experiment/v102-first-stage-audit` (83dcdf42cdba1a22306a989e45f851731fe02c33).
Civilian rescue simulation only, not real-hardware verification.

## Question and fixed experimental scope

The prior v102 stage audit attributed 14/17 valid first-stage failures to
the body overlapping the first obstacle. v103 records actual world lateral
velocity, command, yaw rate, loaded-foot slip, non-foot force and body
envelope margins each native control tick while crossing that obstacle.
The frozen v32 selector, v37 second-stage recovery and original physical
constraints remain unchanged; no terrain, actuator or time-budget changes.
This is a fully observed MuJoCo diagnosis, not a deployable sensor estimator.

- 24 first-prefix fit attempts (97,176 native 2 ms steps; 24 valid).
- 16 disjoint first-prefix validation attempts (67,185 steps; 16 valid).
- 32 disjoint complete normal-origin routes (174,964 steps; 30 valid).
- Total 72 attempts, **339,325 native substeps**, 70 valid. The two invalid
  full-course attempts stay in the raw count, excluded from predictive fit
  and scoring. A further valid route in each fit/test set has no eligible
  labeled overlap window. Feature labels are 100 ms future changes in the
  actual outer and inner margins, obtainable only after native execution.
  Only same-route contiguous five-control windows count.

## v103 — response evidence

No artificial action perturbation and no pose resets. 3,178 labeled windows
from 23 independent fit scenes used to fit two ridge regressions (state-only
and state + command + contact). The validation/test sets share no seeds
with fit and do not update coefficients.

Held-out complete-route overlap statistics (scene means, commands above
0.04 m/s when measuring opposite signs):

| Domain | Eligible valid routes | Lateral tracking MAE | Opposite signs | Mean loaded-foot peak slip |
|---|---:|---:|---:|---:|
| nominal | 8 | 0.133 m/s | 57.1% | 0.160 m/s |
| low friction | 7 | 0.142 m/s | 54.4% | 0.235 m/s |
| high mass | 7 | 0.165 m/s | 61.8% | 0.169 m/s |
| combined | 7 | 0.169 m/s | 59.6% | 0.201 m/s |

Opposite signs are per-route fractions averaged over routes (only frames
with `abs(cmd_y)>0.04`); these are instantaneous time-aligned descriptive
errors, not identified response gains. Oscillatory gait, controller
feedback, lag, yaw and contact perturbations may all contribute. They do
not establish slip as the sole cause.

## v104 — 100 ms margin prediction, frozen selection

Compare constant root lateral velocity + conservative yaw expansion
(persistence) against learned state-only and full command/contact features.
Scene-balanced MAE gives equal weight to each contributing route.
A risk window has future minimum margin <25 mm; scores are correlated
windows, not independent trials.

| 16 validation scenes, 2,322 windows | Scene-balanced MAE | True-positive windows / 64 | False positive |
|---|---:|---:|---:|
| persistence | 6.338 mm | 60 | 23 |
| state-only ridge | 3.909 mm | 55 | 2 |
| full ridge | 4.031 mm | 55 | 2 |

The full model fails the locked admission criterion: it is not at least 5%
better than both baselines in scene-balanced error and loses true positives
versus persistence. Therefore the optional bounded overlap correction is
**not executed**; all test courses run unmodified frozen control. No matched
candidate route or closed-loop gain is claimed.

## v105 — independent complete-course and threshold calibration

| 29 contributing test scenes, 4,184 windows | Scene-balanced MAE | True-positive windows / 73 | False positive |
|---|---:|---:|---:|
| persistence | 6.355 mm | 64 | 32 |
| state-only ridge | 3.783 mm | 47 | 5 |
| full ridge | 3.862 mm | 47 | 3 |

State-only reduces average error by 40.47% relative to persistence;
additional contact/command features do not improve it. The full model's
false positives drop but misses rise 9→26. Smaller error is not sufficient
for safe operation.

An offline calibration fixes the state-only alert threshold at
32.9185238938 mm using validation risk labels only, before inspecting the
test prediction scores, targeting the persistence validation TP count.
Validation TP remains 60/64 and FP falls 23→18. On held-out test, calibrated
state-only TP 61/73, FP 13 (uncalibrated 47/73 and 5; persistence 64/73 and
32). By domain calibrated recall is 9/9 nominal, 11/18 low-friction, 21/21
high-mass, 20/25 combined. The lower FP count (32→13) trades off three
additional misses: no safety certification or live use.

| Full course (8 attempts per domain) | Valid | First qualified | Goal qualified |
|---|---:|---:|---:|
| nominal | 8 | 6 | 1 |
| low friction | 7 | 3 | 1 |
| high mass | 8 | 3 | 0 |
| combined | 7 | 4 | 1 |
| **total** | **30/32** | **16/32** | **3/32** |

These are fresh baseline routes, **not a paired improvement over v102**.
The raw outcomes include 15 exits, 7 contacts, 3 falls, 4 timeouts and 3
successes. A first qualification followed by downstream numerical invalidity
is excluded by the aggregate valid-course rule.

## Reproduction

Use the repository's pinned dependencies and approved reference assets.
```sh
python -m benchmark.fetch_assets
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m training_public.terrain_overlap_v103 --out training_runs/overlap_v103 --workers 6
python -m training_public.terrain_overlap_calibration_v105 --out training_runs/overlap_v103 --lock-only
python -m training_public.terrain_overlap_calibration_v105 --out training_runs/overlap_v103
python -m unittest discover -s tests -p test_terrain_overlap_v103.py -v
```

Raw compressed route receipts, fitted coefficients, split metrics and
threshold lock are in `evidence/overlap_v103/`. The calibration script reads
only validation data to determine its threshold. Reproduction files may be
generated outside the tracked evidence directory.

**Next research decision:** use exact snapshot-matched native perturbation
pairs at overlapping states to quantify actuator/velocity response direction,
delays and confidence conditioned on contact; compare action perturbation to
a no-change continuation. Only then identify control effects. Any candidate
requires a new independent complete-route comparison and retention of prior
valid successes. Do not simply increase the inward bias, nor use prediction
error alone as promotion evidence.
