# v0.36 — Low-friction passage reserve and frozen slip-profile integration

## Question and protocol

Prior v33 had 0/4 low-friction first-gap successes in every test arm. v36 investigates measured outward lateral slip/body-envelope margin while avoiding a blanket reduction in forward command or relaxation of the collision limit. The aim is to improve the weakest terrain perturbation without sacrificing other domains. This is original-geometry normal-origin MuJoCo simulation, not a physical robot, victim detection or safety certification.

All arms use original obstacles, actual initial pose, 20 ms controls/2 ms native physics, strict physical AABB/contact/fall and numeric checks, and original first/second/goal stage limits. No kinematic reset/teleport between stages. Fixture/irregular geometries preserved and all matched seeds share exact physical setup/state SHA/initial xy. Candidate control uses measured current pose, envelope, velocity and contact slip; domain label is not provided to controller. The learned rough gait remains frozen. The baseline uses original v21 continuation; all other arms use same frozen v27 lower second-gap/goal continuation, so v32_lower is the matching downstream comparator for isolating new first-prefix changes.

- **Baseline:** original first/second/goal course.
- **v32_lower:** unchanged v32 20D learned scalar selector first prefix + v27 lower continuation, same actor checksum `6e2cd25481c4b3715308a9ee01e63cb3b82bd8d7db2505734dc1e0f6cce6dd79`.
- **inward_reserve:** from v32's original command, measure projected outer margin using current y velocity over .22 s and actual unused inner clearance. Activate only after entry when projected outer margin is small and inner margin permits (beta from clipped outer/inner factors); add at most .055 m geometric target bias and .10 m/s additional inward y velocity. Retain explicit reserve on both sides (.035 m), original command in non-triggering states and full physical guards.
- **inward_slip:** same bounded inward correction; conditional slowdown only when filtered max loaded-foot slip >.18 m/s, while outward velocity <−.04 m/s and the hazard beta is active. EMA coefficient .2; clipped forward speed reduction to no lower than .32 m/s. This is measured native slip, not oracle friction input. No unconditional braking.
- **learned_v35_lower** supplemental: frozen v35 slip-profile selector, independently fixed checkpoint `75e9aebc6078f626f804fe1046cc4be553bc3cfa57321016c558e3c756756074`; use exact v35 prefix and same v27 lower continuation. Predeclared before main locked validation/test outcomes with same matched cohorts, regardless v35 qualification. This is a separate diagnostic arm, not an independent additional seed cohort. No new model weights, reinforcement training, model-based planning, BPTT or online world model used here.

## Pilot and development-only revision

Dev seeds 36000–01 nominal, 36020–27 low friction, 36040–41 high mass, 36060–61 high strip, 36080–81 combined. Initial pilot continuously biased toward inner space from measured geometry (inward bias .085m, preentry .040m; global slip-responsive slowdown with lower .29m/s), leading to contact and timeout failures. The revised hazard-triggered form above was frozen based on development-only results before locked validation and test. Baseline and v32 dev receipts are exact duplicates across the two actual pilot/revised runs; they were rerun, not independent evidence. Original pilot negative results are retained.

| First-prefix only | Pilot first passes /16 | Pilot low-friction /8 | Revised first passes /16 | Revised low-friction /8 |
|---|---:|---:|---:|---:|
| baseline | 7 | 4 | 7 | 4 |
| v32_lower | 9 | 5 | 9 | 5 |
| inward_reserve | 5 | 3 | 9 | 5 |
| inward_slip | 6 | 4 | 10 | 6 |

Pilot reserve had 4 contacts, 2 gap timeouts, 4 exits; revised reserve 1 contact, 1 gap timeout, 4 exits. Pilot slip had 1 contact, 3 gap timeouts, 5 exits; revised slip 1 contact, 1 gap timeout, 3 exits. Both retain one approach timeout. Pilot 64 native first-only attempts /249,966 physics substeps, revised 64 /249,425. Each had 59/64 numeric-valid rows; all raw invalid receipts are preserved. Each dev pass excludes no rows from summary: seed36021 gap timeout is numerically invalid in all four arms of both runs (aggregate normal spikes 648,821.86–649,747.90 N); seed36027 baseline body exit is numerically invalid in both runs (649,962.54 N). Development success counts here are raw first-prefix status (not a claim of numeric-qualified success or final goal); pilot and revision are on the same development seeds and cannot be treated as independent test gain.

## Locked cohorts

Fresh validation: 14 distinct seeds (36200–01 nominal, 36220–25 low friction, 36240–41 high mass, 36260–61 high strip, 36280–81 combined). Fresh heldout test: 28 seeds (36400–03 nominal, 36420–31 low friction, 36440–43 high mass, 36460–63 high strip, 36480–83 combined). Fixed and irregular seed-family balance maintained. All are disjoint from dev and earlier training/test cohorts. Main four-arm course comparison: 56 validation +112 test attempts. Additional frozen v35 arm: 14 validation +28 test. All individual results include full course native guard/physics accounting; no selection of favourable heldout cases. Each numeric-invalid row remains in all-attempt summary; common-numeric comparison includes only identical seeds for which all compared arms are numerically valid (with invalid attempts not reclassified as successes).

### Validation all attempts

| Arm | First /14 | Second /14 | Qualified goal /14 | Contacts | Exits | Falls | Numeric valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 9 | 4 | 4 | 3 | 4 | 0 | 14 |
| v32_lower | 9 | 4 | 4 | 0 | 7 | 0 | 14 |
| inward_reserve | 8 | 6 | 6 | 2 | 5 | 0 | 14 |
| inward_slip | 8 | 5 | 5 | 2 | 4 | 0 | 13 |
| learned_v35_lower | 8 | 4 | 4 | 0 | 7 | 0 | 13 |

Validation low-friction first/goal (6 per arm): baseline 6/4, v32_lower 6/3, reserve 5/4, slip 5/3, frozen v35 5/3. Relative to comparator, new variants lose first passages. The native supplemental selector activates nonzero profile in two cases (477 controls total). Only active validation goal is 36223 with profile1/298 actual active controls; the other active case is numerical-invalid gap timeout 36225. Other supplemental validation successes used default profile0. No holdout success is inferred from this.


### Test all attempts (locked)

| Arm | First /28 | Second /28 | Qualified goal /28 | Contacts | Exits | Falls | Numeric valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 16 | 4 | 3 | 7 | 15 | 1 | 28 |
| v32_lower | 13 | 2 | 2 | 5 | 16 | 1 | 27 |
| inward_reserve | 15 | 3 | 2 | 6 | 13 | 2 | 28 |
| inward_slip | 15 | 2 | 2 | 4 | 12 | 3 | 28 |
| learned_v35_lower | 12 | 1 | 1 | 5 | 16 | 0 | 27 |

First/second indicators use actual stage statuses; qualified final-goal success requires numeric validity. No raw goal success differs from qualified goal counts in these cohorts. The main candidates reduce aggregate body exits (16→13/12 against v32) but introduce more falls (1→2/3), lose one goal against baseline and do not improve first passage relative to baseline. Their apparent goal improvements on validation do not reproduce on locked test.

### Low-friction target domain, locked test

| Arm | First /12 | Second /12 | Goals /12 | Contacts | Exits | Falls | Numeric valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 8 | 2 | 2 | 3 | 6 | 0 | 12 |
| v32_lower | 7 | 0 | 0 | 2 | 6 | 0 | 11 |
| inward_reserve | 6 | 1 | 1 | 2 | 7 | 0 | 12 |
| inward_slip | 6 | 2 | 2 | 1 | 7 | 0 | 12 |
| learned_v35_lower | 7 | 0 | 0 | 2 | 5 | 0 | 11 |

Both analytic candidates have lower first passage than baseline (8→6) and v32 (7→6); while they bring back one/two goals relative to frozen v32, both introduce an extra body exit in this domain. Slip adaptive ties baseline goal count, **not** an improvement over original baseline. These are new seed groups, not a same-seed rerun of v33's 0/4 first-gap result.

| Domain / family | Baseline first/goal | v32 first/goal | Reserve first/goal | Slip first/goal | v35 first/goal |
|---|---|---|---|---|---|
| nominal (4) | 2/1 | 2/1 | 3/0 | 3/0 | 2/0 |
| low friction (12) | 8/2 | 7/0 | 6/1 | 6/2 | 7/0 |
| mass-high (4) | 1/0 | 0/0 | 2/0 | 1/0 | 0/0 |
| strip-high (4) | 3/0 | 2/1 | 2/0 | 2/0 | 1/1 |
| combined (4) | 2/0 | 2/0 | 2/1 | 3/0 | 2/0 |
| fixed family (14) | 11/2 | 10/2 | 10/2 | 9/1 | 9/1 |
| irregular family (14) | 5/1 | 3/0 | 5/0 | 6/1 | 3/0 |

Cells are paired first-count/final-goal-count, not division. Full test safety regressions include reserve nominal falls 0→2 relative to v32 and low-friction exits 6→7, and slip nominal, strip-high and combined each one fall. Slip has three irregular-family falls vs one v32. Aggregate safety or course progress cannot cancel these per-domain/family failures.

### Common-numeric comparison (exact matched exclusions)

The common-four and common-five sets are identical in each split: validation 13/14 (remove seed36225 from every comparator), test 27/28 (remove seed36421 from every comparator). Numeric-invalid native rows retained:
- validation inward_slip 36225 low-friction FIRST_GAP_TIMEOUT, peak aggregate normal force 651,152.99 N;
- validation learned_v35_lower same seed/timeout, 653,146.45 N;
- test v32_lower 36421 low-friction SECOND_TIMEOUT, 651,159.69 N;
- test learned_v35_lower exact same seed/timeout and force, 651,159.69 N.

These extreme native-force artifacts invalidate those attempts under the existing numeric eligibility contract; they do not invalidate numerical success in other controllers on the same seed, but a common-matched analysis removes the seed for **all** comparators. No numeric-invalid row is removed from all-attempt reporting.

| Arm | Validation first/goal /13 | Test first/goal /27 | Low-friction validation first/goal /5 | Low-friction test first/goal /11 |
|---|---|---|---|---|
| baseline | 8/3 | 15/3 | 5/3 | 7/2 |
| v32_lower | 8/3 | 12/2 | 5/2 | 6/0 |
| inward_reserve | 8/6 | 14/2 | 5/4 | 5/1 |
| inward_slip | 8/5 | 14/1 | 5/3 | 5/1 |
| learned_v35_lower | 8/4 | 11/1 | 5/3 | 6/0 |

Inward-slip seed36421 actually completed successfully with numeric validity, but common-test comparison removes it because both frozen selectors on that seed were numeric invalid. Hence 2→1 common-matched slip goals and 2→1 low-friction slip goals. This materially changes the all-attempt tie on low-friction goal count against baseline. No selective suppression or threshold relaxation.

## Actual controller activation and failure localisation

Revised reserve and slip corrections are used only on measured hazard. Validation reserve606 correction controls; slip708 corrections/156 slowed controls. Test reserve955 corrections; slip1046 corrections/277 slowed controls. Counts are actual commands with positive inward increment or slowdown, not planned quota. Some goal completions use no correction and are not evidence of the new behaviour; selected actual active cases below are explicit.

| Test arm | First failures | Before entry x | Not fully rear clear | Rear clear |
|---|---:|---:|---:|---:|
| baseline | 12 | 0 | 10 | 2 |
| v32_lower | 15 | 0 | 12 | 3 |
| inward_reserve | 13 | 0 | 11 | 2 |
| inward_slip | 13 | 0 | 12 | 1 |
| learned_v35_lower | 16 | 0 | 15 | 1 |

The v33 phase measurement again identifies failures before full rear-body clearance; this is a physical localisation category rather than a causal proof. Inward reserve did not solve first-passage reliability. Both reserve and slip examples below first pass in original comparators but fail later; new first-prefix state may alter continuation outcome, not a demonstration that a baseline first-gap failure was repaired.

| Actual selected case | Domain | First / final status | Native substeps | Goal error (m) | Peak edge (m) | Tall contact (N) | Reserve / slowed controls |
|---|---|---|---:|---:|---:|---:|---:|
| reserve 36426 | low friction | SUCCESS / SUCCESS | 7630 | .06223946 | .72477017 | 0 | 36 / 0 |
| slip 36426 | low friction | SUCCESS / SUCCESS | 8200 | .03809423 | .75905759 | 0 | 36 / 6 |
| slip 36421 | low friction | SUCCESS / SUCCESS | 7900 | .04853045 | .73645360 | 0 | 43 / 9 |
| reserve 36482 | combined | SUCCESS / SUCCESS | 7680 | .03921991 | .75655576 | 0 | 10 / 0 |

Matched baseline 36426 reached first pass but ended SECOND_BODY_CLEARANCE_EXIT; v32 ended SECOND_TIMEOUT, both analytic variants complete. Seed36421 baseline ended SECOND_CONTACT, while v32/v35 numeric-invalid SECOND_TIMEOUT; as noted, omit this seed only in common analysis. Seed36482 baseline and v32 ended SECOND_BODY_CLEARANCE_EXIT; reserve completes, slip still exits. Each actual successful controller case retained full native proof.

### Frozen v35 selector activation (not credited as new learned test success)

Validation profiles: 12 profile0 and 2 profile1; 477 active controls across two active episodes. Test profiles: 20 profile0, 7 profile1, 1 profile2; 2,341 active controls across 8 active episodes. None of the **eight active test episodes** achieved a full goal. The sole test success 36460 (strip-high, 7800 physics steps, error .069899m) reused profile0, **zero active controls** and exact v32 corresponding success. Therefore this cannot be attributed to learned slip adaptation. The v35 supplemental actually loses first/goal performance against preceding v32, though it has zero falls in this test. It is an honest negative integration result; no claim that a learned policy reached a test goal via active adaptation.

## Actual physics budget

| Cohort | Attempts | Native 2ms physics steps | Numeric-valid attempts |
|---|---:|---:|---:|
| Initial first-only pilot | 64 | 249,966 | 59 |
| Revised first-only dev (same dev seeds) | 64 | 249,425 | 59 |
| Main locked validation | 56 | 348,195 | 55 |
| Main locked test | 112 | 624,866 | 111 |
| Frozen V35 supplemental validation | 14 | 85,552 | 13 |
| Frozen V35 supplemental test | 28 | 149,515 | 27 |
| Full course subtotal | **210** | **1,208,128** | **206** |
| Total across development and locked runs | **338** | **1,707,519** | **324** |

All native attempts counted, including failed and numerically invalid. Development comparator reruns are counted as physical work, not independent statistical samples. Demo rendering replays, if any, are not counted again in experiment budget.

## Qualification

Unchanged strict v30 gate: candidate must improve both aggregate first pass and full goal, retain each domain and fixed/irregular family first/goal/numeric valid count, and not increase contacts/exits/falls/first-phase risk or clearance guards, against both original baseline and frozen v32 lower, in validation and test, under full-attempt and identical common-numeric comparison. Neither revised analytic candidate passes. Supplemental frozen v35 fails against both comparators, including on common matched subsets. No default change, no online world-model policy, no new model weights in this stage.

## Reproduction and evidence

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/go2-v36-mpl
python -m training_public.terrain_low_friction_reserve_v36 --split pilot --workers 3 --out /tmp/v36_repro
python -m training_public.terrain_low_friction_reserve_v36 --split dev --workers 3 --out /tmp/v36_repro
python -m training_public.terrain_low_friction_reserve_v36 --split all --workers 3 --out /tmp/v36_repro
python -m training_public.terrain_slip_integration_v36 --workers 2 --out /tmp/v36_repro
python -m unittest discover -s tests -p 'test_terrain_low_friction_reserve_v36.py' -v
```

Original pilot files retain their original arm names (archived `pilot_inward_reserve` / `pilot_inward_slip` filenames, row arm inward_reserve/inward_slip); explicit pilot CLI now routes the pilot-only functions under `pilot_` arm labels. Thus labels in regenerated pilot files may include the explicit pilot prefix, not evidence of different physical parameter settings. Archived split pilot slip has two ordered parts, avoiding an oversized blob; all raw row order and per-control traces retained.

Complete evidence: [evidence/low_friction_reserve_v36](../evidence/low_friction_reserve_v36): intact original initial pilot, revised dev, locked main and supplemental native receipts; no overwriting pilot with revised outputs. Main [summary.json](../evidence/low_friction_reserve_v36/summary.json) retains main four-arm metrics and common-numeric gates, supplemental frozen hash and per-case rows separately. No new policy weights. Every selected demo is native simulated replay, not a representative success rate or actual hardware claim.

### Selected actual native demo

[active_inward_slip_demo.mp4](../evidence/low_friction_reserve_v36/active_inward_slip_demo.mp4) replays test seed36426, inward-slip low-friction success: 8,200 native physics steps, 36 actual inward-reserve controls, 6 slowed controls, 15 stable goal controls, 0.03809423 m final error and 0.75905759 m peak envelope edge, no tall-obstacle force. The nested reserve controller receipt records 94 calls where frozen v32 scalar supplies control; this is not v35 active-profile adaptation. Video H.264 640×360, 290 frames / 17.40 s. Full video decode passed and every physical [JSON sidecar](../evidence/low_friction_reserve_v36/active_inward_slip_demo.json) field was verified equal to the corresponding archived heldout receipt. The renderer asserts equality of the entire native receipt before encoding. This is selected simulated feasibility, not a general success rate or safety claim.

```bash
MUJOCO_GL=egl python -m training_public.terrain_low_friction_demo_v36 \
  --archive /tmp/v36_repro --arm inward_slip --seed 36426 \
  --out /tmp/active_inward_slip_demo.mp4
```
