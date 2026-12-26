# v0.40 — Native contact-feedback second-strip release (experimental)

## Mechanism and limits

Prior v37 had no successful release from six actual reverse/retry attempts; v39 produced one selected successful integrated reverse/retry case in a different first-prefix context. The unresolved obstacle is actual body/leg contact loading near the raised third strip before full second-gap passage. v40 tests a physically interpretable support-reacquisition / single-foot action, not another target-root command retuning.

Two recent preprints motivate this separation: Zhang et al., [A Differentiable Stabilization Layer for Blind Quadruped Stair Locomotion](https://arxiv.org/abs/2612.40524) (arXiv preprint v1, 24 Dec 2026), use history plus contact/stability representations and constrained residual stabilization. Wang, [Adapting Strong Receding-Horizon Quadruped Stair Policies](https://arxiv.org/abs/2612.40820) (arXiv preprint v1, 24 Dec 2026), separates action selection, physical identification/tracking compensation and nominal retention. v40 takes only the mechanism-level inspiration: observed contact and support geometry before constrained physical actuation; preserve frozen route logic separately. No reproduction of either paper, no use of their reported success metrics as ours, no claim of trained differentiable stabilizer or neural dynamics identification. The controller is analytic phase feedback with train-only profile calibration in native simulation.

## Actual protocol

Old comparator: v39 integrated inward-slip first prefix followed by frozen v37 reverse/retry second/goal, normal origin. Candidate uses exact same live first-prefix state and same second controller outside one bounded contact intervention; original v21 normal-origin full-course baseline included in locked validation/test. Original terrain, actuator effort/velocity limits, stage budgets (480 second/250 goal), body envelope and tall-contact guard, no physics reset after the course begins. No hardware, no victim detection, no claimed sensor-only inference. All measurements come from actual MuJoCo contact, geometry and body state.

Measured stall: 24 controls of progress <.015m and |vx|<.08m/s while raised strip rear not clear; nonfoot load ≥12N, selected leg strip force ≥8N, at least two other feet actually loaded. Admission requires measured side envelope margins≥.04m, actual first-box rear clearance+.05m, upright>.86, z>.20m and heading reasonable. Rank actual snag-leg force with load tie-break; do not lift heavily when support absent. Only one attempt. Store exact native integration state vector (and hash), actual q and policy action histories, leg loads, per-leg strip forces, body state/time/substeps at actual onset. Not a carried reset: the live state continues.

Phases:
1. **PREPARE:** use actual current foot geometry anchors; gradual bounded root-reference rise/shift toward other support centroid, small vertical contact-target adjustment using native terrain ray; stance Jacobian-transpose preload encoded as limited target offset. No body position assignment. Require six consecutive controls of all three other feet demonstrating >5N load, COM barycentrics inside support triangle, low measured root speed and nonfoot load<12N before entering swing.
2. **LIFT / REACH / LOWER:** body-frame DLS joint target toward measured initial foot and finite terrain-relative landing; only selected foot swings, three support feet tracked to actual anchors. Confirm unload (<3N and lift≥.025m for five consecutive controls), actual forward reach≥.04m. Abort if other support is lost for three controls or physical clearance/posture admission no longer holds. No forced swing if unsupported.
3. **DWELL:** ten consecutive controls with selected foot >5N, three other support feet loaded, actual reach≥.04m, upright>.92, speed<.12m/s, nonfoot load<5N. Only then strict local step success. This is not equivalent to full course completion.

Direct absolute joint PD targets are computed from native q, clipped to joint ranges, per-leg DLS delta bounded, native actuator effort/speed clipping and per-2ms AABB/tall-contact/numeric force guard retained. Direct nonfinite/warning/force>10kN stops intervention; actual partial native step counts recorded. Frozen reference histories updated from actually issued absolute joint target before handback. When no eligible contact onset or after abort, fallback is original v37 reverse/retry controller; retain all failure reasons and do not force unsafe attempts.

Two fixed analytic profiles (conservative versus stronger body-reference rise, shift, lift and reach; full numerical settings in source/config). Native train-only profile evaluation with same seeds and full course old comparator, no neural gradient training. Predeclared selection lexicographically maximizes numeric-valid attempts, fewer falls/contacts/exits, full-goal successes, strict local steps, then conservative profile tie. Freeze selected profile before independent validation/test; no retuning. New seed groups: training40000–01 nominal,40020–23 low friction,40040–41 mass-high,40060–61 strip-high,40080–81 combined; validation40200–01 etc. with four low-friction; test40400–03 per other domain and40420–27 low friction. All fixed/irregular and five physical domains, no overlap across these groups or v39. Early seed/arm matching via exact setup, initial state SHA and first-prefix trajectory/status/handoff hash checks.

## Train-only calibration (actual normal-origin native rollouts)

36 courses (12 seeds each old command-recovery comparator and two direct profiles), all numeric-valid. Old reverse 61,560 substeps, profile0 57,997, profile1 58,022; total177,579 actual physics substeps.

| Train arm | First /12 | Second /12 | Goal /12 | Contacts | Exits | Falls | Numeric valid | Contact attempts | Strict local step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| old reverse | 4 | 1 | 1 | 3 | 5 | 1 | 12 | 0 | — |
| contact0 | 4 | 1 | 1 | 3 | 6 | 1 | 12 | 2 | 1 |
| contact1 | 4 | 1 | 1 | 3 | 6 | 1 | 12 | 2 | 1 |

Old comparator executes four reverse/retry schedules (79 reverse /120 retry controls). Profile0 147 actual direct controls; profile1 170. Both candidates tie in strict local step, numeric-valid, full goal and aggregate risk; both have one additional body exit vs old. Predeclared conservative tie selects profile0. No evidence of course qualification from training. No learned gradient steps, only two fixed real physics profile evaluations. Selection receipt `selection.json` frozen before validation/test.

**Actual local skill success, not mission success:** nominal train seed40000 original inward-slip first prefix; measured genuine SECOND stall onset at x2.09377450m, selected leg index2, other foot loads approximately61.0/60.9/47.6N, selected normal load .020N while that leg experiences actual raised-strip nonfoot snag84.54N. The selected foot is initially lightly loaded; demonstrated achievement is physical lift/advance/recontact, not unloading a fully loaded stance. Conservative profile enters LIFT after actual stable-support preparation30 controls, then 22 lift, 24 reach, 27 lower, eleven dwell-stage controls (ten consecutive valid loaded dwell). Max measured lift .12897194m, reach .06105958m; three other feet support throughout after unload, final dwell10. Strict local step at control114. Stronger profile reaches strict local step135, lift .13019822m, reach .08060042m, other-support minimum3. Both full courses still SECOND_TIMEOUT, as old reverse. This is not recovery-to-goal evidence.

Low-friction train40022 has only two actually loaded feet at onset and 117.23N nonfoot loading, selected leg0 snag62.22N. Both profiles abort PREPARE after33/35 controls on physical envelope/posture admission, before any lift/reach/dwell phase; subsequent live course ends SECOND_BODY_CLEARANCE_EXIT. No fabricated supported stance or forced swing. Peak achieved lift alone is not sufficient for local success.

## Frozen validation

| Arm | First /12 | Second /12 | Goal /12 | Contacts | Exits | Falls | Numeric valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| original baseline | 8 | 1 | 1 | 2 | 6 | 0 | 12 |
| old reverse | 9 | 3 | 2 | 1 | 6 | 1 | 12 |
| contact_selected | 9 | 4 | 3 | 1 | 7 | 1 | 12 |

36 actual courses /205,969 physics substeps, all numeric-valid. Profile0 actually attempts three contact preparations (104 controls): two NO_STABLE_THREE_SUPPORT and one ABORT_ENVELOPE_OR_POSTURE; zero actual unload/reach/dwell. Low-friction 40222 is a new full goal after an **aborted preparation** and live continuation, not strict single-foot release success. Other successful cases40220/40280 have no contact attempt. Old reverse on same validation seeds succeeds40220/40280. Despite one additional full goal, contact exits increase6→7, so no risk qualification. Original baseline has zero falls versus candidate one. No change to locked profile after validation.

## Frozen independent test

| Arm | First /24 | Second /24 | Qualified goal /24 | Contacts | Exits | Falls | Numeric valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| original baseline | 10 | 2 | 2 | 2 | 17 | 0 | 23 |
| old reverse | 8 | 2 | 2 | 2 | 15 | 0 | 23 |
| contact_selected | 8 | 2 | 2 | 2 | 16 | 0 | 23 |

72 courses /362,318 actual 2ms physics substeps. Exact first status/hash/substeps/handoff and measured summary match old reverse for all candidate seeds. The successful old/new missions are identical seeds40400 nominal and40423 low-friction, with identical final goal distances and physics step counts; **neither has any actual contact intervention.** Therefore no new full course success or independently validated local step. Original baseline successful seeds40460 and40481 are different conditions; no matched new completion claim relative to old.

Low-friction test: baseline first5/8 goal0, old reverse first3/8 goal1, contact first3/8 goal1. Test old/new contact/fall count unchanged but exits increase5→6 in low-friction; no safety promotion. The matched candidate intervention never achieves a loaded dwell on test. Specifically:

| Actual contact test attempt | Domain | Initial measured foot loads (N) | Initial nonfoot force N | Direct controls | Skill status | Course status |
|---|---|---|---:|---:|---|---|
| 40424 | low friction | 0 /46.864 /.0048 /71.574 | 114.386 | 42 | NO_STABLE_THREE_SUPPORT | SECOND_BODY_CLEARANCE_EXIT |
| 40480 | combined | 38.879 /121.452 /29.394 /.0413 | 31.354 | 31 | ABORT_ENVELOPE_OR_POSTURE | SECOND_BODY_CLEARANCE_EXIT |

Actual profile attempts2 and 73 direct controls, all PREPARE. 40424 max lift .00390040m and reach .01146584m; 40480 no positive lift or reach. Neither enters LIFT, REACH, LOWER or DWELL. Native support gate prevents a forced unsupported swing, but both live courses still exit; abstention is not a successful safe recovery. This is the remaining bottleneck: stable three-other-foot support acquisition under native strip snag/contact geometry. Validation had the same phase-admission failure. Training local success on a three-loaded stance does not generalise to independent stuck states.

### Numeric validity, all-attempt and common-matched

Train36/36 and validation36/36 numeric valid. Test all arms share invalid seed40421 low-friction FIRST_GAP_TIMEOUT during original first prefix, not active contact skill. Peak recorded aggregate normal force baseline651,066.278N, old and new650,708.685N. This extreme native artifact is retained and marked invalid; no hidden success. Same invalid seed excluded for every arm in test common analysis (23/24), all raw goals/first/second counts and contacts/exits/falls remain identical after common exclusion. No numeric-invalid contact intervention observed.

### Complete physical work and decision

| Cohort | Native courses | Actual native 2ms physics steps | Numeric valid |
|---|---:|---:|---:|
| train profile calibration | 36 | 177,579 | 36 |
| locked validation | 36 | 205,969 | 36 |
| locked test | 72 | 362,318 | 69 |
| **total** | **144** | **745,866** | **141** |

All actual attempts include failure. Candidate must strictly improve full-goal completion against both original baseline and old reverse without per-domain/family risk or numeric regression, and second/first-stage retention, in validation and test, all-attempt and common-valid. **Gate FAIL** (validation additional exit; test no added goal and extra exit vs old). This retains v39 controller and public default unchanged. No new deployable actor, model-based task decision, tracking compensation claim or real robot claim.

Interpretation: v40 demonstrates one genuine strict local contact-phase step from a naturally stuck training trajectory (both calibration profiles), but zero independent phase completions. Two-support preparation did not establish stable three-other-foot support. Future work should treat stance support transfer under snag load as a separately tested lower-layer skill rather than increase lift/residual amplitude or claim task completion from partial release. Papers are motivating abstractions, not reproduced results.

## Reproduction

Pinned environment from repository. No protected or private assets, original public scene and pinned rough gait.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/go2-v40-mpl
python -m training_public.terrain_contact_release_v40 --split train --workers 3 --out /tmp/v40_repro
python -m training_public.terrain_contact_release_v40 --split validation --workers 3 --out /tmp/v40_repro
python -m training_public.terrain_contact_release_v40 --split test --workers 3 --out /tmp/v40_repro
python -m unittest discover -s tests -p 'test_terrain_contact_release_v40.py' -v
```

Exact compact evidence: [evidence/contact_release_v40](../evidence/contact_release_v40/), nine XZ-compressed actual route receipts, train-only selection receipt, summary with all/common metrics and numeric-invalid list. Each active attempt includes full actual native carried integration state and SHA256, reference/last/command history, initial q, contact loads/forces, phase events, measured per-control contact/foot/body trace and actual clipped absolute joint-target sequence with native step counts. Training profile parameters and thresholds in source and summary/config. Independent receipt tests verify matched physical setup and exact old/new first prefix, integration-state hash, target count and finite numeric arrays, strict local phase outcome, and no course promotion.

### Selected exact native local-step training replay

[train_step_course_timeout_demo.mp4](../evidence/contact_release_v40/train_step_course_timeout_demo.mp4) shows nominal train seed40000, profile0, actual support preparation, selected foot lift/reach/lower and ten valid loaded dwell controls. The complete native route still ends **SECOND_TIMEOUT**. On the same training seed and identical total9,080 physics substeps, old reverse ended x=2.06721375m without strip rear clearance; contact0 ended x=3.18870893m with strip rear physically clear (phase1, second tall-box rear not yet clear), reducing goal distance1.61462772→.64633663m, with identical peak outer edge .78653241m and 0N tall contact. Stronger contact1 also attains strict local step but ends x2.14165041m without strip rear clearance. This is meaningful *training-only partial forward progress*, not full second-gap completion, held-out generalization or safety qualification.

Replay asserts equality of the entire native recorded receipt before encoding. [JSON sidecar](../evidence/contact_release_v40/train_step_course_timeout_demo.json) exact physical and skill fields independently checked. H264 640×360 full decode passed,319 frames/19.14s,114 direct controls, max actual lift .12897194m, actual reach .06105958m, dwell10; native final state and timeout label retained. No generated motion.

```bash
MUJOCO_GL=egl python -m training_public.terrain_contact_release_demo_v40 \
  --archive /tmp/v40_repro --split train --arm contact0 --seed 40000 --profile 0 \
  --out /tmp/train_step_course_timeout_demo.mp4
```
