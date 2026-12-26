# v0.33 — First-gap rear-clear capture and frozen learned selector integration

## Research question and outcome

Is the dominant first-gap failure an unstable terminal handoff or a body-envelope violation while the robot still occupies the passage? Can explicit terminal capture, a short anticipatory margin guard, or the unchanged v32 learned scalar selector improve native normal-start course completion?

**Result:** the baseline first-gap failures predominantly occur *before* full rear-body clearance (12 of 13 locked test failures). Terminal capture alone does not improve first-gap passage rate; the anticipatory guard raises passage from 7/20 to 9/20 but cannot pass the strict all-domain safety/completion gate. The separately locked diagnostic reusing the actual frozen v32 selector reaches 10/20 first-gap passes and 3/20 full goals (baseline 7/20 and 0/20). All three selected goals have nonzero actual learned-scalar activation. However, its validation performance regresses, the test high-strip first-pass rate drops relative to the original baseline, other per-domain risks regress, and v32 itself is not qualified. **No policy promotion.** No new neural weights, new low-level joint policy, world-model policy control, BPTT or hardware test in v33.

## Native protocol and controls

- Original two-box obstacle geometry, actual normal reset, same goal at [3.6,0] m and 15-control settled goal, same whole-body envelope guard, physical contact/fall checks and numerical validity checks. Control interval .020 s, native simulation step .002 s. No physics pose reset between first passage, second passage and final goal.
- Five perturbation domains: nominal, low friction, high mass, high strip, combined; fixed/irregular geometry families evaluated independently. Fresh disjoint dev seeds 33000/1, 33020/1, 33040/1, 33060/1, 33080/1; validation 33200/1 etc.; final test four seeds per domain 33400–03, 33420–23, 33440–43, 33460–63, 33480–83. Every arm within a cohort has identical seed, domain setup (including state SHA256, physical modifiers, strip layout/quaternions) and initial xy.
- The baseline is the original v21 course arm. The three analytic experimental arms use the same frozen v27 lower second/goal continuation, with the following first-gap variants:
  - `v30_reacquire`: frozen v30 reacquisition prefix, no new terminal capture.
  - `capture_only`: supports actual full rear clearance (rear body AABB beyond rear face + .02 m) and continued bounded feedback rather than treating the root x coordinate alone as clearance. Trigger at root x≥1.77 m with accepted entry and actual rear clearance. Target x=1.925 m, lateral centre y=-.47 m, lateral outer reserve .025 m; 15 stable controls retain the strict first-gap gate.
  - `anticipatory_capture`: additionally estimates lateral AABB margin 0.14 s ahead using measured current lateral velocity; it is an analytic short-horizon projection, not a learned world model or a safety guarantee.
- Supplemental `learned_v32_lower` was declared before v33 test outcomes as a separate diagnostic arm **irrespective of the v32 qualification decision**. It uses the exact unchanged v32 selector for first-gap native prefix and the same v27 lower continuation. It is not an independent test *cohort*: it shares matched validation/test scenarios with the main arms. No new training, validation-based model choice or test-tuned weights in v33.
- The v32 20-feature scalar network controls `alpha` (blend strength of analytic lateral/heading corrections, forward speed 0.42−0.06 alpha m/s), not direct 12-joint targets. Its learned predictions are used only inside margin gate; outside margin ≥.11 m guard strength zero, OOD fallback to frozen analytic rule, tight-margin floor retains at least rule strength. The third-party low-level gait remains frozen. Native geometry/contact/odometry observations are simulator-derived; not a hardware sensor-only claim. v33 supplemental actor checksum exactly `6e2cd25481c4b3715308a9ee01e63cb3b82bd8d7db2505734dc1e0f6cce6dd79`.

The original baseline uses a different second/goal continuation from experimental arms. Therefore full-goal improvements relative to baseline cannot be attributed only to learned first-prefix action; compare v30 reacquire with the same continuation for the closer comparison. The first-prefix outcomes are measured independently of that downstream continuation.

## Actual physical evidence

| Cohort | Attempts | Native 2ms physics substeps | Numerically valid |
|---|---:|---:|---:|
| Dev (first prefix only; four analytic arms) | 40 | 165,787 | 40 |
| Locked validation, main four arms | 40 | 237,889 | 40 |
| Locked test, main four arms | 80 | 422,705 | 80 |
| Supplemental frozen v32 validation | 10 | 49,970 | 10 |
| Supplemental frozen v32 test | 20 | 119,299 | 20 |
| Full-course subtotal | **150** | **829,863** | **150** |
| Total including dev | **190** | **995,650** | **190** |

All full-course validation/test arms share the same 10/20 numeric-valid seeds. There is no filtered subset advantage: the common-numeric analysis equals all-attempt analysis. Overall peak logged aggregate normal contact force 3,367.606 N in validation; all finite/no numeric-invalid receipts under original guard. Numeric eligibility does not imply safe or successful completion. Development all four arms retained the actual per-control trace; locked all-course records retain first-prefix phase summaries, native continuation traces, hashes, exact setup and safety outcomes.

### Development, first gap only

| Arm | First pass / 10 | Body exits | Contacts | Entry miss | Gap timeout |
|---|---:|---:|---:|---:|---:|
| baseline | 4 | 4 | 1 | 1 | 0 |
| v30_reacquire | 3 | 6 | 0 | 0 | 1 |
| capture_only | 3 | 6 | 0 | 0 | 1 |
| anticipatory_capture | 6 | 3 | 0 | 0 | 1 |

These are development-only data, not evidence of full-route success or independent generalization.

### Locked validation (all attempts)

| Arm | First /10 | Second /10 | Final goal /10 | Contacts | Body exits | Falls | Numeric valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 6 | 1 | 1 | 2 | 3 | 1 | 10 |
| v30_reacquire | 6 | 0 | 0 | 1 | 4 | 0 | 10 |
| capture_only | 5 | 3 | 2 | 1 | 4 | 1 | 10 |
| anticipatory_capture | 6 | 3 | 2 | 2 | 5 | 1 | 10 |
| learned_v32_lower | 4 | 0 | 0 | 3 | 3 | 1 | 10 |

### Locked test (all attempts)

| Arm | First /20 | Second /20 | Final goal /20 | Contacts | Body exits | Falls | Numeric valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 7 | 0 | 0 | 2 | 16 | 0 | 20 |
| v30_reacquire | 7 | 2 | 1 | 1 | 14 | 1 | 20 |
| capture_only | 7 | 2 | 2 | 1 | 13 | 0 | 20 |
| anticipatory_capture | 9 | 3 | 2 | 1 | 14 | 1 | 20 |
| learned_v32_lower | **10** | **3** | **3** | 1 | **12** | 0 | 20 |

Counts use the original terminal status contract; first/second/full successes use all attempted courses as denominator (not just survivors of each previous stage).

## Failure localisation: body still occupying the passage

First-prefix 50 Hz measurement: robot time, pose/root velocity, upright/yaw, body AABB lower/upper xy, foot loading and slip, nonfoot load, aggregate normal force sample and actual command. Phase is measured at sample time: 0 = before entry x, 1 = entered x region without full rear AABB clearance, 2 = full rear AABB ≥ rear face+.02 m. Phase 1 is an occupancy/proximity category, not proof of sole causal mechanism.

| Locked test arm | First failures | Phase 0 | Phase 1 (not rear clear) | Phase 2 (rear clear) | Failure after target x reached |
|---|---:|---:|---:|---:|---:|
| baseline | 13 | 0 | 12 | 1 | 1 |
| v30_reacquire | 13 | 0 | 13 | 0 | 1 |
| capture_only | 13 | 0 | 13 | 0 | 1 |
| anticipatory_capture | 11 | 0 | 11 | 0 | 0 |
| learned_v32_lower | 10 | 0 | 9 | 1 | 1 |

This localisation explains the limited effect of terminal capture alone: most first-gap failures happen before its physical eligibility. The capture-only test actually starts capture in seven cases (197 controls); anticipatory in nine (275 controls). Their validation capture counts are six/198 and six/148. Many failures do not even reach true rear clearance. The anticipatory result is evidence for further investigating in-passage envelope tracking, not proof that a simple lateral projection fixes body contacts under perturbation. Low-friction remains 0/4 first passages for every test arm.

## Frozen learned scalar: measured activation and risks

The supplemental validation logged 477 actual learned controls over ten native attempts; test 925 over twenty. These are computed where the selector actually supplies the scalar, not merely whether its model file loaded. All three full mission successes show nonzero learned controls:

| Seed | Domain / family | Learned controls | Physics substeps | Final goal error (m) | Peak edge (m) | Obstacle force (N) | Stable controls |
|---|---|---:|---:|---:|---:|---:|---:|
| 33440 | mass-high / fixed | 50 | 8,170 | .08326350 | .72238732 | 0 | 15 |
| 33461 | strip-high / irregular | 81 | 8,940 | .07397365 | .73021605 | 0 | 15 |
| 33480 | combined / fixed | 28 | 7,890 | .11367151 | .79453884 | 0 | 15 |

No OOD fallback or tight-margin floor occurred in these three successful prefixes (but other attempts may use fallback). Combined seed has only ~.00546 m outer margin to the .8 m envelope threshold at peak; not a robust safety margin.

| Seed | Original baseline terminal | v30 reacquire terminal (same continuation as learned) | Frozen learned diagnostic |
|---|---|---|---|
| 33440 | FIRST_BODY_CLEARANCE_EXIT | FIRST_BODY_CLEARANCE_EXIT | SUCCESS |
| 33461 | SECOND_BODY_CLEARANCE_EXIT | FIRST_GAP_TIMEOUT | SUCCESS |
| 33480 | SECOND_CONTACT | SECOND_BODY_CLEARANCE_EXIT | SUCCESS |

The frozen selector yields these new exact test successes, not a causal claim that learned scalar alone explains all course-level outcomes. Its validation reduces first passage 6/10→4/10 versus both original comparators and introduces zero goals, including more mass-high contacts. Domain-level test regressions remain:

| Domain (4 each) | Baseline first/goal | v30 first/goal | Capture-only first/goal | Anticipatory first/goal | Learned first/goal |
|---|---|---|---|---|---|
| nominal | 2/0 | 2/1 | 2/2 | 3/1 | 4/0 |
| low friction | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| mass-high | 0/0 | 1/0 | 1/0 | 1/1 | 2/1 |
| strip-high | 3/0 | 2/0 | 2/0 | 3/0 | 2/1 |
| combined | 2/0 | 2/0 | 2/0 | 2/0 | 2/1 |
| fixed (10) | 5/0 | 6/1 | 6/2 | 6/1 | 6/2 |
| irregular (10) | 2/0 | 1/0 | 1/0 | 3/1 | 4/1 |

In this table cells are **first-count/final-goal-count**, not division of one count by another. Learned test nominal fails to retain v30's goal; high strip first passage is lower than baseline; nominal contacts increase relative to baseline (0→1). Validation includes a new high-strip fall and regression of nominal/low-friction first passage. Aggregate progress cannot cancel these risks.

## Qualification and selected demonstration

Original strict gate requires improvement in both aggregate first pass and full goal, plus no first/goal/numeric regression and no increased contacts/exits/falls/first contacts/first exits/first falls/realign-guard/cross-margin exits for each of five domains and both geometry families, compared against both baseline and v30 reacquisition, in validation and test under all-attempt and common-numeric analysis. Both capture candidates fail. The separate learned diagnostic likewise fails against both comparators in both splits, with all rows numeric-valid. There is no default route upgrade and no safety certification.

Selected actual heldout replay clips (not a representative success-rate reel):
- `assets/terrain_success_selector_mass_v33.mp4` (seed 33440, actual first-gap baseline exit to full success, 17.34 s / 289 frames).
- `assets/terrain_success_selector_combined_v33.mp4` (seed 33480, actual baseline second contact to full success, 16.80 s / 280 frames).

Rendering uses native MuJoCo frames and labels live learned-control count, real pose, elapsed simulation time and course phase. The replay entry point asserts the **entire** native receipt equals the exact archived test row before encoding. The JSON sidecars retain exact seed, domain, first/final statuses, physics count, goal error, final xy, peak edge/contact, stable controls and actual learned count. Both H.264 640×360 clips were independently fully decoded without error and every sidecar field checked against the archived test rows. This is simulated navigation, not real-robot or victim detection.

## Reproduce

From repository root with pinned training dependencies/assets:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/go2-v33-mpl
python -m training_public.terrain_terminal_capture_v33 \
  --split dev --workers 3 --out /tmp/v33_repro
python -m training_public.terrain_terminal_capture_v33 \
  --split all --workers 3 --out /tmp/v33_repro
# Supplemental arm declared before test outcomes; no retraining v32:
python -m training_public.terrain_success_integration_v33 \
  --workers 2 --out /tmp/v33_repro
python -m unittest discover -s tests -p 'test_terrain_terminal_capture_v33.py' -v
python -m unittest discover -s tests -p 'test_terrain_success_integration_v33.py' -v
MUJOCO_GL=egl python -m training_public.terrain_terminal_capture_demo_v33 \
  --archive /tmp/v33_repro --arm learned_v32_lower --seed 33440 \
  --out /tmp/terrain_success_selector_mass_v33.mp4
MUJOCO_GL=egl python -m training_public.terrain_terminal_capture_demo_v33 \
  --archive /tmp/v33_repro --arm learned_v32_lower --seed 33480 \
  --out /tmp/terrain_success_selector_combined_v33.mp4
```

Complete archived development/validation/test evidence: [evidence/terminal_capture_v33](../evidence/terminal_capture_v33). Main metrics and gates are in [summary.json](../evidence/terminal_capture_v33/summary.json); supplemental native rows and frozen SHA receipt are separately retained, avoiding an overwrite of the original four-arm summary. See v32 model card and results for training details. v31 offline world-model qualification is unrelated to controller admission; it was not used in this v33 native route experiment.
