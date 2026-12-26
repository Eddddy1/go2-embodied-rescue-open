# v39 — independent first-to-second integration and actual recovery replay

**Experimental, no promotion.** The frozen v37 second-pass terminal/recovery profiles are evaluated on 42 fresh normal-origin layouts with six matched arms. This is a separate cohort from v37 dev/validation/test and v38 train/validation/test. Based only on the v37 development diagnosis (stalls before third-strip rear clearance and inner-envelope contacts), specify terminal, v32+recovery, v36-slip+recovery as the new arms before their first locked candidate rollouts. The comparator-only v39 runs had already started, so the new arms are not a blind pre-registration; no v39 candidate outcomes selected parameters. No controller parameters were changed after freezing v37. v38 failed its offline selection gate and is **not** used for training admission or online control.

All use the original geometry, normal origin, same 2ms native physical guards, 480 second and 250 goal control budgets; exact matching setup and initial position. The v32+terminal and v32+recovery have exact same first status, native steps, handoff and trace hash as v32_lower; slip+recovery has the exact same first-stage records as inward_slip. No teleport, fixture replacement, relaxed contact, or time budget change. Only later controller differs. The original baseline uses v21's different second/goal continuation and is not a sole causal comparator.

## Matched all-attempt results

| Split / arm | First | Second | Qualified goal | Contact / exits / falls | Numerically valid |
|---|---:|---:|---:|---:|---:|
| Validation baseline | 5/14 | 1/14 | 1/14 | 2 / 9 / 1 | 14/14 |
| Validation v32_lower | 9/14 | 4/14 | 3/14 | 4 / 3 / 2 | 14/14 |
| Validation inward_slip | 8/14 | 4/14 | 3/14 | 4 / 4 / 0 | 14/14 |
| Validation v32_terminal | 9/14 | 4/14 | 3/14 | 4 / 4 / 1 | 14/14 |
| Validation v32_recovery | 9/14 | 4/14 | 4/14 | 4 / 3 / 1 | 14/14 |
| Validation slip_recovery | 8/14 | 3/14 | 3/14 | 4 / 4 / 0 | 14/14 |
| Test baseline | 14/28 | 3/28 | 3/28 | 7 / 9 / 3 | 27/28 |
| Test v32_lower | 15/28 | 3/28 | 2/28 | 5 / 12 / 4 | 27/28 |
| Test inward_slip | 14/28 | 3/28 | 2/28 | 8 / 12 / 3 | 27/28 |
| Test v32_terminal | 15/28 | 3/28 | 3/28 | 5 / 12 / 3 | 27/28 |
| Test v32_recovery | 15/28 | 3/28 | 3/28 | 5 / 13 / 3 | 27/28 |
| Test slip_recovery | 14/28 | 3/28 | 3/28 | 7 / 13 / 3 | 27/28 |

Low-friction test (12 per arm), first/second/goal: baseline 7/1/1; v32 7/2/2; inward_slip 7/2/2; terminal 7/2/2; v32+recovery 7/2/2; slip+recovery 7/1/1. Thus, no new second-gap gain on target domain. Validation (6 low-friction per arm) first/second/goal: 4/1/1, 4/2/2, 5/2/2, 4/2/2, 4/2/2, 5/2/2. Test conditional second pass given first pass is low-friction 1/7, 2/7, 2/7, 2/7, 2/7, 1/7, not 1/12 or 2/12 as the conditional denominator.

All arms had the **same numerically invalid FIRST_GAP_TIMEOUT** seed39427; peak aggregate simulated normal force approximately 652395 N, a numerical artifact, not a hardware force. Kept all attempts. Common-numeric validation 14, test 27; first/second/qualified-goal counts unchanged and no qualification on either cohort. The unchanged v30 gate and v37 scoped second/goal risk gate both fail for every new arm. No default change, no deployment safety claim.

## Actual reverse/retry intervention

Validation v32_recovery = 5 actual recovery starts (100 reverse and 150 retry controls), slip_recovery = 4 starts (80 reverse/120 retry). Test v32_recovery = 5 starts (100/150), slip_recovery = 5 starts (100/150). Recovery sequence completion denotes reaching the bounded control duration/exit condition, **not** release or route success. No v32_recovery test success activated reverse/retry. One slip_recovery test success did: combined perturbation seed39480. Matching inward_slip timed out at the second segment (goal distance 1.59065m), both v32 second candidates exited; original baseline also reached the goal. Candidate actual one start at x=2.047095m, non-foot contact 42.433N, two loaded feet, 20 reverse and 30 retry controls, 4 margin controls, 20 terminal controls; 8,260 actual native substeps, final goal error .09121997m. This is a selected actual full-course feasibility result for a coupled intervention, not proof that reverse/retry alone caused success, nor evidence of aggregate superiority. [Selected actual replay](../evidence/second_integration_v39/active_recovery_demo.mp4) and [native receipt](../evidence/second_integration_v39/active_recovery_demo.json).

Another mass-high case 39440: both new v32 terminal/recovery reached goal with no reverse/retry (terminal 22 controls); frozen v32_lower failed. Credit terminal behavior, not recovery activation. All original negative samples retained.

## Budget, reproducibility

84 validation courses /516,838 actual 2ms substeps; 168 test courses /913,471; total **252 courses /1,430,309** substeps. 246/252 numerically valid. Separate v38 offline training and v37 experiments are not recounted. Render replays excluded from experiment budget.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m training_public.terrain_second_integration_v39 --out /tmp/v39_repro --arms all --workers 3
python -m unittest discover -s tests -p 'test_terrain_second_integration_v39.py' -v
MUJOCO_GL=egl python -m training_public.terrain_second_integration_demo_v39 --archive /tmp/v39_repro --arm slip_recovery --seed 39480 --out /tmp/active_recovery_demo.mp4
```

All 12 locked per-arm lossless receipts and [summary](../evidence/second_integration_v39/summary.json) record all attempts, common validity, exact v37 controller source/parameter and frozen v32 weight hashes, conditional second pass, and full gate results. No new weights in v39. Cross-runner physics tolerances required where necessary, rather than claiming universal bitwise replay.

The selected v39 replay is silent H.264, 640×360, 292 frames /17.52s, full decode passed. The renderer asserts entire native receipt equality before encoding; physical sidecar confirms 15 stable goal controls, peak edge .73260771m and 0N tall-obstacle contact force. This does not certify the robot or aggregate safety.
