# v42 — bounded actuator tracking-lead diagnostic

**Research-only; no promotion based on this experiment alone.** Inspired by the actuator-level tracking compensation vs decision-level adaptation separation in Y. Wang, [Adapting Strong Receding-Horizon Quadruped Stair Policies](https://arxiv.org/abs/2612.40820) (2026-12-24 preprint). That study concerns different stair controllers and perturbations; this is an independent, bounded native Go2 test, not a reproduction or a claim of improved physical safety.

The frozen v32 first prefix and v37 recovery-profile second/goal controller are identical for all three arms. Only the raw rough-reference output in SECOND is adjusted. The causal feedback is the previous executed joint target minus current observed joint angle, clipped to 0.035 rad per joint with gain 0.12 and deadband 0.045 rad. Compensation is allowed only for loaded feet, for errors aligned with the current nominal tracking direction; it is zero on unloaded feet, when direction reverses, when support/attitude/clearance or slip gates fail, and outside the second raised strip. The lag correction uses no domain ID or simulator mass/friction/gain label, but inherits the original known-course geometry and contact probe. The native torque and speed limits, body/obstacle contact gates, 2 ms substeps, 20 ms control period, normal-start initialization and route budgets remain unchanged. The three arms are the matched control with instrumentation only, stall-only compensation, and near-strip compensation. All candidate constants fixed before locked cohorts; no tuning on locked results.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m training_public.terrain_tracking_lead_v42 --out /tmp/v42 --workers 3
python -m unittest discover -s tests -p 'test_terrain_tracking_lead_v42.py' -v
```

Results are recorded below after the independent test completes. No new training weights are created by this diagnostic.

Implementation detail: when a nonzero correction is applied, the frozen policy's next-step action history is the effective joint-limited target, including any existing joint-range clipping on other joints. On zero correction we return the original raw vector exactly. Thus the activated intervention couples bounded tracking lead with effective-target history, not a pure independent actuator-gain compensation. A paired, uninstrumented v37 run versus the v42 control at validation seed 42200 returned identical native receipt (excluding the new tracking diagnostic and arm label), with 5,376 substeps and SECOND_BODY_CLEARANCE_EXIT.

## Locked result
| Split / arm | First | Second | Full goal | Contact / exits / falls | Numeric valid |
|---|---:|---:|---:|---:|---:|
| Validation control | 7/13 | 2/13 | 2/13 | 3 / 7 / 0 | 13/13 |
| Validation stall lead | 7/13 | 3/13 | 3/13 | 3 / 5 / 0 | 12/13 |
| Validation near lead | 7/13 | 4/13 | 3/13 | 2 / 4 / 1 | 13/13 |
| Test control | 9/20 | 5/20 | 5/20 | 3 / 11 / 0 | 19/20 |
| Test stall lead | 9/20 | 4/20 | 4/20 | 3 / 11 / 0 | 20/20 |
| Test near lead | 9/20 | 2/20 | 2/20 | 3 / 12 / 0 | 20/20 |

Validation 39 native courses / 232,097 actual 2-ms substeps; test 60 / 339,501; total 99 / 571,598. 97/99 numerically valid. The first prefix is exactly matched for all three arms in both cohorts, not credited to the intervention. Low-friction test full goals are 2/8, 2/8, 0/8; near-lead harms the target domain. Both original strict route and scoped second-stage gates fail in all/common evaluation. One validation stall-lead numeric failure at 42201 (peak aggregate 649,073 N, numerical simulation artifact), and one test control invalid 42421 (19,527 N) remain in all-attempt records. Common-numeric validation 12/13, test 19/20; on test full goal 5,3,2 respectively. No promotion, no hardware deployment.

Test actual activations: stall lead 130 controls in 7/20 routes, near lead 727 in 9/20; max per-axis correction .035 rad. Across all SECOND controls (duration-weighted, therefore descriptive rather than matched-time causal error), nominal joint-target RMS is .26684/.26621/.25430 rad. Lower tracking RMS does not translate into route robustness. Inference-time tracking compensation in isolation is not established as the bottleneck.

The locked seed 42440 is a selected valid-paired mass-high example of physical feasibility: near-lead completes full course while comparator exits, but the overall test regresses. Seed 42421 stall-lead succeeds with actual 25 activated controls, yet the original control has a numeric artifact, so this pair is not evidence of a common-valid improvement. All receipts and per-control diagnostics are retained in [evidence](../evidence/tracking_lead_v42/summary.json). 

## Native replay receipts
[Mass-high common-valid selected native replay](../evidence/tracking_lead_v42/active_tracking_valid_pair.mp4), exact same archived receipt, 9,130 native steps, 77 actual lead controls, 0.046997 m goal error, 0 N original tall-obstacle contact, peak body edge 0.762491 m. Comparator and stall lead both exit with valid numerics. [Low-friction selected replay](../evidence/tracking_lead_v42/active_tracking_success.mp4), 9,880 steps; 0.153604 m goal error with 15 stable controls; the comparator is numeric-invalid, not a valid-paired superiority result. The replay entry point checks complete native receipt equality before encoding. Both MP4s are simulation-only silent H.264, 640×360, and fully decoded successfully. Replay and parity-check substeps are excluded from the 571,598 experimental budget.
