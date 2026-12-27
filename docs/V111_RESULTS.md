# v109–111: Lateral response time scale and terrain-dependent drift

**Offline simulation diagnostic; no policy promotion.** Parent:
experiment/v108-counterfactual-response, b547f1d5a7bf1adb8af5fd28793596c2be75e30d.
The previous v108 controlled 40 ms pulses produced only 0.356 mm
differential displacement across 100 ms at actual obstacle overlap.
Rather than increasing command amplitude, this study tests whether
the effect develops at the gait time scale and whether it can overcome
the naturally occurring motion of the frozen gait. Inspired by
[short-horizon tracking adaptation](https://arxiv.org/abs/2612.40820)
and [closed-loop policy priors](https://arxiv.org/abs/2612.41247);
neither method is reproduced.

## v109: Design and exact counterfactuals

Fresh seeds in all four original domains, each normal reset run twice:
flat (tall boxes and raised strips lowered below floor before the first
native control, as v100) and original obstacle terrain. The same v32 prefix
and physical boundary/stop checks apply, even in flat condition. The
flat and obstacle trajectories are not identical physical states, so
their descriptive difference is not a randomized single-contact intervention.

Up to three samples per prefix at interval >=44 controls, when body
envelope overlaps the original first box x-range and forward demand >0.30.
At each actual sample, reuse v106 full-MjData clone, deterministic reference,
control history and RNG state. Evaluate four genuine sustained branches:
baseline, negative and positive ±0.055 m/s lateral command offsets,
and exact duplicate baseline at the same starting body-frame transform.
Each branch executes at most 20 native controls (400 ms); measure
4/10/20-control endpoints (80/200/400 ms). Earlier endpoints are prefixes
of the same long branch and **not** extra independently run trials.
No post-release effect is measured. All physical guard stops and numeric
flags are kept. Duplicate zero receipts and the first control's real
parent state signature must match exactly; no future branch information
ever enters the live controller.

| Stage / scope | Normal-origin attempts | Original dynamics steps | Sampled states | Short branches | Branch steps |
|---|---:|---:|---:|---:|---:|
| v109: 12 flat + 12 obstacle prefixes | 24 | 95,712 | 69 | 276 | 55,200 |
| v110: 12 flat + 12 obstacle prefixes | 24 | 98,503 | 72 | 288 | 57,301 |
| v111: 24 flat prefixes + 24 obstacle full routes | 48 | 224,341 | 134 | 536 | 105,613 |
| **Total** | **96** | **418,556** | **275** | **1,100** | **218,114** |

All 96 attempts and 1,100 branches numerically valid. Total 636,670
2 ms dynamics substeps, with 218,114 separate short-branch substeps.
Only 24 complete original obstacle routes; 72 prefix simulations.
No training gradients, model changes, or hardware deployment.

## v110: Practical-effect admission

Before validation, a duration can be considered only if **every** obstacle
domain has >=6 complete triplets, >=80% complete coverage, >=70% of complete
triplets with one-sided inward actual minimum-margin gain >=1 cm, and
zero newly adverse branches versus the unchanged continuation. Select the
shortest qualifying duration; otherwise abstain.

In the 12 obstacle validation scenes, 36 states were sampled; at 400 ms
35 complete comparisons, only **7/35** reach the practical 1 cm threshold,
and median margin gain 5.278 mm. At shorter horizons none reach threshold.
The signed differential displacement is 0.375/2.338/15.416 mm at
80/200/400 ms. Local directional response is no longer the problem by
itself: useful margin and consistency are insufficient. No duration is
admitted, and v111 evaluates the frozen controller only.

## v111: Independent held-out response

Equal seed sets for each surface, but captured states arise from their
respective original trajectories.

| Surface | Horizon | Complete comparisons | Median signed differential y | Median inward minimum-margin gain | ≥1 cm gain |
|---|---:|---:|---:|---:|---:|
| flat | 80 ms | 69/69 | 0.330 mm | 0.092 mm | 0 |
| flat | 200 ms | 69/69 | 2.404 mm | 0.970 mm | 0 |
| flat | 400 ms | 69/69 | 15.139 mm | -3.336 mm | 1 |
| obstacle | 80 ms | 65/65 | 0.427 mm | 0.199 mm | 0 |
| obstacle | 200 ms | 63/65 | 2.696 mm | 1.105 mm | 0 |
| obstacle | 400 ms | 60/65 | 14.423 mm | 2.891 mm | 2 |

No new adverse branch where the corresponding unchanged branch reached the
endpoint; incomplete obstacle branches are retained and not counted as
successful responses. The differential response / signed-command-integral
ratio at 400 ms is 34.41% flat, 32.78% obstacle, compared with only
3.75% and 4.85% at 80 ms. The longer time scale allows appreciable response
without increasing amplitude, but does not establish sufficient control.
The negative flat margin event despite positive y response reflects the
closest side at branch start not necessarily remaining the closest at the
endpoint; it is not proof of an inverse actuator direction.

The decisive distinction is natural motion magnitude. At 400 ms the median
unchanged-branch absolute lateral drift is **10.58 mm flat vs 26.56 mm
obstacle**. The one-sided inward treatment moves only **7.59 vs 6.81 mm**
relative to the unchanged branch; inward displacement exceeds absolute
baseline drift in 20/69 flat vs **3/60 obstacle** comparisons. These ratios
are descriptive, not an identified terrain-only effect or proof of slip.
A signed difference between opposite inputs is not the one-sided correction
available to a controller. On actual obstacle branches, centimeter-scale
drift dominates this bounded input's margin benefit.

Normal-origin first stage flat diagnostic succeeds 23/24; original full
obstacle runs first stage 8/24 and goal 3/24, all valid. The flat cases are
only prefixes with terrain colliders disabled, not equivalent full-route
success. This suggests geometry/terrain conditions account for substantial
difficulty of the unchanged controller, but simultaneous removal of both
tall boxes and strips does not isolate their separate interactions.
No candidate in v111, so no claimed paired live controller gain.

## Decision and next research priority

**Stop micro-tuning lateral command:** v105 observational error,
v108 short intervention, v111 sustained amplitude have not improved
held-out full-course success. The longer response is real but too small
relative to the disturbance, with only 2/60 meaningful test margins.
Next, separate raised terrain strips from tall obstacles with a four-arm
same-seed factorial geometry diagnostic: original, strips-only,
boxes-only, both removed before reset controls. Preserve original body
corridor, controller, initial state, time budget and endpoints; distinguish
first and final stage, actual support/foot-slip and collision loads.
Require raw normal-origin matched receipts; do not claim modified-scene
success as real-course navigation. Isolate whether geometry/contact
interaction or guide/low-level response remains the primary bottleneck
before any fresh locomotion training or changes. If useful, follow
with physically validated contact-aware teacher primitives, not another
blind threshold sweep.

## Reproduction

```sh
python -m benchmark.fetch_assets
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m training_public.terrain_response_horizon_v109 --out training_runs/response_horizon_v109 --workers 6
python -m training_public.terrain_response_horizon_audit_v111 --out training_runs/response_horizon_v109
python -m unittest discover -s tests -p test_terrain_response_horizon_v109.py -v
```

Raw compressed native receipts, summary, held-out admission and drift
audit: `evidence/response_horizon_v109/`. No additional physical steps
are counted for descriptive posthoc analysis. Test data do not tune any
control threshold.
