# v175–v177: physical timeout diagnosis, signed-motion qualification, heading-aware online planning

## Question and why we changed the plan

The previous instrumented simulated marker qualification is a separate successful observation study, not an end-to-end rescue robot. A grid-feasible U-shaped navigation timeout remained. Before attempting new frontiers or a temporary search goal, we asked whether these routes were actually stalled, map-infeasible, mislocalized, or simply consuming their 38 s physical deadline.

The original v64 layout family, v82 censored 72 range rays and same noisy measurement streams, planning clearance .55 m, live guard .48 m, original deadline 38 s and actual physical .35 m goal remain fixed. The frozen public PPO and actual MuJoCo dynamics are unchanged. No marker feedback, known boxes, true pose or offline goal distance enter runtime planning. The simulated target/navigation goal remains the original position. The known obstacle grid path below is an **offline comparator only**. No hardware, human/victim detection or safety claim.

## v175: actual diagnosis from fresh normal origins

Eight original concave U layouts (four nominal, four extreme range perturbations), plus two compact, one L, one stagger control, all fresh. 12 complete native runs, 206,820 2 ms steps, twelve numeric-valid, 3 physical goals, 9 timeouts, 0 fall/obstacle contact/out-of-bounds. All eight U layouts have an offline feasible .55 m grid path (7.31–7.59 m), but **all eight physically time out** and retain a search path throughout. The one stagger is grid-infeasible at unchanged margin and times out; no margin/box changes.

Native controller receipts at each 0.1 s include actual selected command, reason, estimated XY/yaw, target heading, original range-derived guard and map status. Independent physical pose and known-box feasibility are appended only by the evaluator. Map snapshots include actual prior/updated occupancy, range noise/dropout, boundary, and path cells. No forward-guard violations in the archived audit.

| Diagnostic for 8 U routes | Measured |
|---|---:|
| First forward command | 6.5–11.5 s |
| Total turn/align-turn command time | 12.2–20.1 s |
| Last 5 s estimated displacement | 1.19–1.39 m |
| Final actual goal distance | .359–2.993 m |
| Final odom XY error | .003–.075 m |
| No-path decision ticks | 0 across eight U routes |

Seven/eight routes end substantially short of the physical goal; even the .359 m endpoint fails the original .35 m criterion. Last 5 s of all eight show continued translation, not persistent no-path stalls. The initial planned trajectory is largely behind the initial body heading; the actual body must pivot to follow it. Actual U-route forward rate median .26316 m/s (1,728 commanded-forward intervals), actual yaw rate median .40384 rad/s (1,186 turn intervals). These are measured physical rates under the actual frozen policy, not nominal commands. At a typical 7.4 m grid path, pure translation at the measured median would take roughly 28 s, and the measured turn occupancy is already 12–20 s; this budget illustration is not a formal lower bound or a promise of feasible completion. More blind viewpoint recovery would not address the demonstrated dominant time cost.

A first 12-run serialization preflight physically ran 206,820 steps and printed the same statuses, then the aggregate archive failed on a NumPy integer JSON encoding error. Maps preserved under `preflight_serialization/`, summary corrected and all 12 diagnostic routes repeated. Every archived preflight/repeated map array, range and drop-mask array matches exactly. The partial preflight is disclosed separately, not an additional independent run or fully audited native receipt cohort.

## v176: reverse probe and structural heading-aware route objective

The pinned public policy's deployment command range contains negative longitudinal velocity; that alone does not imply physically useful reverse tracking. We first performed a separate flat probe, not a rescue mission: 8 paired normal starts on the same model and frozen policy with ±.40 m/s for 3 s, then zero command, 4.5 s probe duration. 16 normal-origin attempts /36,000 native steps, all numeric-valid. Identical world-relative initial condition variation on a flat open surface is not a broad domain-generalization study.

| Probe | +.40 forward | −.40 reverse |
|---|---:|---:|
| Signed actual progress at 3 s (median) | .4053 m | .1567 m |
| Max absolute lateral drift | .0373 m | .0142 m |
| Minimum upright cosine | .9992 | .9992 |
| Min base height | .3060 m | .3060 m |
| Max final planar speed | .00028 m/s | .00065 m/s |
| Preset progress ≥.25m + stable/stop criteria | 8/8 | **0/8** |

Reverse moves in the intended direction but too slowly for the predeclared qualification. It is **rejected** from the route controller. No reverse route case was run and no higher reverse command was swept after this result.

Instead, preserve the whole existing path/controller and test whether heading-aware path planning can lower estimated turn expenditure without relaxing a physical guard. The only planning change is A* state `(grid_y, grid_x, incoming_heading)`: retain original blocked cells, original soft occupancy/unknown cost, no diagonal corner cut, start-cell handling, existing rolling replanning and tracking. The objective is original weighted grid distance plus measured forward-speed / measured yaw-speed × heading change. This gives a fixed **0.65165 m/rad** turn-equivalent coefficient from the actual development rates. The initial heading is the original estimated yaw, not a quantization shortcut; subsequent heading is the actual planned grid-edge direction. No change to gait, commanded speeds or guard. The old cell-only planner is the exact default through a pure planning hook; the candidate is a separate class on an experiment branch.

The coefficient and source are locked before the independent test. Lock SHA `fb06c87bd688260f13f369a9ad3b29d2b54bb5c39bc79209b781d28017ed5c14`. Independent tiny-grid Dijkstra verifies A* optimal cost and no corner-cutting; each runtime candidate plan is compared to the original planner on **the same observed map snapshot** as an offline diagnostic (original plan not used to control candidate). This comparison is an objective-level counterfactual on that map, not a matched physical route.

12 matched development candidate runs: 206,990 steps, 12 numeric-valid, 3/12 physical goals retained, 0/8 U goals, zero guard violations/unsafe outcomes. On candidate map snapshots 857/943 jointly feasible plans have lower modeled objective and planned turn than the original path, 0 worse. Yet physical goal count does not rise. One U candidate (17521) actually stalls near the route boundary of its observed map, final goal distance 1.17→4.869 m while safe guards halt motion; preserve this regression. No reweighting after observing development.

## v177: independent matched native route test

16 fresh matched original layout seeds: eight U (four nominal/four extreme), four compact, two L and two stagger, baseline/candidate each actual normal origin. Held-out test was not used to select coefficient. Original full-course obstacle/v127/9cm experiments are separate from these flat obstacle topologies.

| Physical outcome, same true goal and 38 s budget | Original | Heading cost |
|---|---:|---:|
| All independent goals | 6/16 | 6/16 |
| U goals (grid feasible) | 0/8 | 0/8 |
| Compact / L | 4/4 + 2/2 | 4/4 + 2/2 |
| Stagger (grid infeasible, retained) | 0/2 | 0/2 |
| Actual timeout | 10/16 | 10/16 |
| New / lost physical goal | — | 0 / 0 |
| Native numeric valid | 16/16 | 16/16 |
| Obstacle contact/fall/OOB | 0/16 | 0/16 |
| Forward-guard audit violations | 0 | 0 |
| Native 2 ms substeps | 261,360 | 261,060 |

All six successes retained; no new success. 1,836 real online candidate planning calls, including 701 no-path calls. Of 1,135 jointly feasible same-map path comparisons, 1,070 have a lower turn-weighted objective (94.27%), 0 worse; 65 tie. Candidate expanded-state count median 3,787, max 8,481; this is search work, **not** a latency/realtime qualification. The lower objective does not translate to physical turning time or completion: across eight independent U routes, actual time in turn/align commands rises from 120.5 s total to 122.3 s (+1.8 s); six/eight final goal residuals are worse, median paired residual difference +.386 m. The model-level optimization is real, the end-to-end improvement is absent. A planner using approximate heading changes and a scalar equivalent speed does not capture the target-tracking/turning dynamics and replanning interactions of this closed-loop gait.

[Actual native path overlay](../assets/nav_heading_cost_v177_paths.png) shows fixed development and held-out U examples, actual trajectory positions and original goal circle. Known obstacle rectangles are visualized only after the experiment. Candidate no default promotion; neither reverse nor heading cost solved U timeouts.

## Evidence and next decision

72 primary normal-origin actual probes/routes = 56 true navigation routes (12 baseline dev /12 candidate dev /32 matched test) 936,230 native steps +16 flat signed-motion probes 36,000 = **972,230 native 2 ms steps**, all 72 numerical-valid. In addition 12 serialization preflight runs /206,820 actual physics steps, separately disclosed (map arrays match but missing full final receipts). Zero gradient updates. No person/marker/hardware claim in this navigation-only batch.

Do not keep tuning the abstract turn weight or forcing reverse. First test a motion-level transition that addresses actual turning occupancy: a small bounded simultaneous forward+yaw arc **only** when the original controller would turn, and a stricter measured guard verifies the entire forward sector and turn clearance. Compare the actual response to pure turn at matched native flat states before any route implementation. If this does not preserve turning response and safely add actual progress, stop this branch of experiments and deliver the accumulated failure evidence. A separate future possibility is the previously studied qualified flat SSQP contact-aware control, but do not claim its local flat results solve U or full rubble missions.

```bash
python -m pip install -r requirements-training.txt -r requirements-marker.txt
python -m benchmark.fetch_assets --cache .asset_cache
python -m training_public.nav_frontier_diagnose_v175 --cache .asset_cache --out evidence/reproduced_heading --split diagnostic
python -m training_public.nav_reverse_probe_v176 --cache .asset_cache --out evidence/reproduced_heading
python -m training_public.nav_frontier_diagnose_v175 --cache .asset_cache --out evidence/reproduced_heading --split development
python -m training_public.nav_frontier_diagnose_v175 --cache .asset_cache --out evidence/reproduced_heading --split test
python -m training_public.nav_frontier_report_v177 --path evidence/reproduced_heading
python -m training_public.nav_heading_plot_v177 --path evidence/reproduced_heading --out /tmp/heading_paths.png
python -m unittest discover -s tests -p 'test_nav_heading_cost_v177.py' -v
```

No additional models, private training data or third-party assets redistributed. Evidence is under `evidence/nav_frontier_v177`. All conclusions scoped to the original flat native navigation benchmark, not modified rescue terrain or real robot.
