# v0.30 — first-gap feedback, entry reacquisition and native continuation

## Scope and protocol

Native normal-origin full navigation course with original v21/v27 rubble
strips, both actual tall collision boxes, final goal [3.6,0], radius .18m
and 15 stable controls. Original actuator torque-speed, joint-range,
500Hz whole-body y envelope ±.8m, actual tall obstacle normal force >1N,
fall and numerical eligibility checks remain unchanged. No pose reset,
external force, easier geometry or relaxed collision threshold after
time zero. Oracle pose/known map and attributed frozen rough locomotion;
**no v28/v29 world-model inference, learned actor, policy BPTT or online
model-assisted control**. Not victim detection, sensor-only navigation
or hardware validation.

Original lower first passage .66m wide; upper first passage .58m.
Second upper passage is .66m wide versus .58m lower. A nominally wide
second lane does not establish actual feasibility of the alternative
first passage or crossing between obstacles. First-stage budget held
fixed at 220 approach + 380 traversal 20ms controls. Goal and subsequent
budget/physical conditions remain v21/v27. First modified arms require
actual entry, full rear of collision envelope clear of first box +.02m,
then stable first handoff; no assumption that root position alone
establishes physical clearance. All attempts retained. Full goal is
counted only when numerical eligibility also holds; first passage
columns count native first-stage SUCCESS status, even if later numerical
invalidity occurs.

### Five locked main arms

1. `baseline`: original v14 first passage, frozen v21 baseline second
   passage and final goal return.
2. `v27_lower`: same exact v14 first passage, v27 lower envelope feedback
   for second passage, unchanged goal return.
3. `first_feedback`: retain original v14 lateral approach and normal
   forward demand; measure conservative whole-body AABB midpoint and
   lane margin, blend corrective lateral/yaw feedback only near the
   measured lane edge (margin <.085m; blend saturates at .02m). Apply
   same original first entry location/root-yaw requirement. Second and
   final phases frozen v27 lower controller.
4. `first_reacquire`: same selective feedback, plus measured entry
   reacquisition before first tall obstacle if actual lane margin/heading
   is not good. Five consecutive robust controls release hold; physical
   entry criterion not waived. Front guard stops if actual body is too
   close to obstacle while not aligned. Hold is part of existing first
   traversal budget, no extra time or reset. Same v27 lower continuation.
5. `upper_both`: upper first passage with reacquisition; v27 upper
   continuation. Alternative initial lane changes actual traversal, not
   teleportation. Second-stage transfer logic remains bounded and all
   native guards unchanged.

Paired setup identity (seed, domain, physical setup and initial xy)
verified exactly for all arms in each split. **Only baseline and v27_lower
share exact unchanged first-prefix trace/handoff**; modified first
controllers have deliberately different traces and must not be described
as identical-prefix interventions.

## Development pilot retained, revision frozen before validation/test

Five physical domains as v18: nominal, low friction, mass high, strip
high and combined, with fixed/irregular original terrain parity in each.
Development 29800+20i, two consecutive seeds per domain; validation
30000+20i (two/domain), test 30200+20i (four/domain). All split seed groups
disjoint. Initial always-on geometric approach and first traversal
(`prefix_pilot`) was tested first, then replaced using **same development
seeds only** by original approach plus near-edge selective blend. Both
development runs stop after first passage; not full-goal trials.

| Dev first-only run | Baseline | Feedback | Reacquire | Native attempts | Native substeps |
|---|---:|---:|---:|---:|---:|
| Always-on pilot | 5/10 | 3/10 | 3/10 | 30 | 130,146 |
| Revised selective feedback | 5/10 | 5/10 | 5/10 | 30 | 122,299 |

All60 dev attempts numerically eligible, total252,445 native substeps.
The pilot failed (always-on feedback reduced first passage), retained as
`development_pilot_first_only.json.xz`; revised development
`development_first_only.json.xz` ties baseline, not a new independent
development gain. Pilot archive labels are first_feedback/first_reacquire
from original run; reproduction CLI identifies these as pilot_feedback/
pilot_reacquire. Physical traces and failures preserved. Both original
first controller implementations retained in source. No test selection
or retrospective geometry change.

## Locked native main results

**150 native full-course attempts**, 50 validation +100 test, total
251,607 +519,003 = **770,610 physical 2ms substeps**. All attempted cases
remain denominators, including invalid numerical receipts and stopped
routes. Main strict gate requires both aggregate first-pass **and** final
goal gain, non-regression in every physical domain and fixed/irregular
subfamily for first/goal success, contacts, exits, falls, first-specific
risks, numerical eligibility, re-alignment/front and crossover stops.
Both all-attempt and common-numerically-valid comparisons must pass
against both baseline and v27 lower. All three new arms fail.

| Split | Arm | First | Second | Final goal | Tall contacts | Body exits | Falls | Numeric valid |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Val | baseline |4/10|2/10|1/10|0|7|0|10/10|
| Val | v27_lower |4/10|0/10|0/10|1|6|0|9/10|
| Val | first_feedback |5/10|0/10|0/10|1|5|0|9/10|
| Val | first_reacquire |6/10|0/10|0/10|1|6|0|9/10|
| Val | upper_both |2/10|0/10|0/10|2|5|0|9/10|
| Test | baseline |10/20|4/20|4/20|3|9|0|19/20|
| Test | v27_lower |10/20|5/20|5/20|4|8|0|19/20|
| Test | first_feedback |10/20|7/20|6/20|2|7|1|18/20|
| Test | first_reacquire |10/20|7/20|6/20|2|9|1|18/20|
| Test | upper_both |3/20|1/20|1/20|7|9|0|19/20|

The revised first controllers improve validation first handoff count,
but independent test aggregate first passage remains 10/20 for baseline,
v27 lower and both new lower-first arms. Both first-feedback variants
reach 6/20 final goals versus baseline4/20 and v27 lower5/20, yet each
adds one actual test nominal-domain fall and one additional numeric-
invalid combined-domain episode. Reacquire removes two baseline first
ENTRY_MISS outcomes, but first body exits increase 5→7; two actual hold
entries and releases in test, one in validation. Feedback first contacts
2→1 and first body exits unchanged5; upper both has first contacts7 and
first passage3/20. Neither new lower arm solves first aggregate goal:
some first-pass successes displaced by failures in other seeds, and
post-handoff dynamics can materially change whole-route outcome.
Upper both loses heavily on actual first passage despite later nominal
wider second lane.

Mean test goal distance (all attempts) baseline1.629m, v27 lower1.557m,
feedback1.377m, reacquire1.279m, upper both2.555m. Better distance and
more selected successful routes do not override gate failures.

### Common-numeric subset and risk artifacts

The common-numeric subset is **8/10 validation, 18/20 test** when requiring
every main arm eligible; the supplemental arm below does not change these
common seed sets. The two excluded validation seeds30041/30061 and two
test seeds30261/30281 remain present in all-attempt receipts.

| Split | Baseline first/goal | v27 lower | Feedback | Reacquire | Upper both |
|---|---:|---:|---:|---:|---:|
| Validation, common8 |3/1|3/0|4/0|4/0|2/0|
| Test, common18 |10/4|10/5|10/6|10/6|3/1|

Test common-numeric contacts/exits/falls: baseline2/9/0, v27 lower3/8/0,
feedback2/7/1, reacquire2/9/1, upper both7/8/0. Validation common-numeric
contacts/exits/falls: baseline0/6/0, v27 lower1/6/0, feedback1/5/0,
reacquire1/5/0, upper both2/4/0. Gate failure persists even with common
eligibility. Main 139/150 numerically eligible:
- Val 30061 v27_lower/feedback/reacquire SECOND_TIMEOUT, peak total
  normal force651,622.59N; 30041 upper_both FIRST_GAP_TIMEOUT,
  758,254.75N.
- Test 30261 baseline/v27_lower/feedback/reacquire FIRST_GAP_TIMEOUT,
  652,128.61N; 30281 feedback/reacquire FIRST_GAP_TIMEOUT,739,841.63N;
  30281 upper_both FIRST_GAP_TIMEOUT,737,440.89N.

These extreme simulated contact spikes are invalid numerical artifacts,
not measured real loads or safe operating limits; not deleted and not
successful routes. All exact per-domain and fixed/irregular data in
`summary.json` and XZ receipts. In particular test first-feedback/
reacquire nominal first count improves 3→4 but adds a fall; strip-high
first pass drops 2→1. Aggregate equality is not safety nonregression.

## Supplemental continuation ablation

Validation main first_reacquire reached 6/10 genuine first handoffs but
none reached goal under v27 lower continuation; compare unchanged v21
baseline second/goal after **exactly that first_reacquire prefix**.
The supplemental arm was motivated by observed validation, designed
and frozen before any test results, so its validation is exploratory,
independent test is the relevant evidence. No new controller tuning,
no model inference, no root reset. Exact first passage hash, first
substeps, handoff, diagnostics and setup identity verified for all
30 matched seed cases against main first_reacquire.

| Split | First | Second | Final goal | Contacts | Exits | Falls | Numeric valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| Val |6/10|3/10|2/10|1|5|1|10/10|
| Test |10/20|4/20|4/20|2|10|0|18/20|

Validation improves full goals relative main first_reacquire, but adds
one mass-high second-stage fall; it is not held-out evidence.
Independent test no improvement over original baseline4/20; reduces
falls vs main first_reacquire1→0 while exits9→10, and goal6→4.
Supplemental same seed invalid numerical receipts 30261/30281 as
first_reacquire, peaks652,128.61N/739,841.63N. Common-all-six numeric subset
validation8: first4/8, second2/8, goal2/8, risks1 contact/4 exits/0 falls;
test18: first10/18, second4/18, goal4/18, 2 contacts/10 exits/0 falls.
Paired-only common eligible first_reacquire vs supplemental9/10 val,
18/20 test. Mean all-attempt test goal distance1.451m.
Gate still fails, no promotion or selection of a new default.

Supplemental 30 actual full-course attempts, 60,403 +116,335 =
176,738 native physical substeps. Full main+supplemental **180 attempts,
947,348 native 2ms substeps**, 167/180 numerical eligibility. Plus
60 first-only dev attempts and 252,445 physical substeps; combined
240 native attempts, 1,199,793 substeps. These are matched trials with
shared seeds/physical prefixes; not independent samples of environment
generalization. Validation motivation and dev pilot are tracked separately.

### Selected actual held-out physical executions

- **Seed30203, nominal irregular family**, original baseline and v27 lower
  both fail first body clearance exit at x1.54781,y−.62990, 3529 native
  substeps, edge .8001519m. Selective first_feedback/first_reacquire
  both complete first passage (4410 native substeps; 47 guard controls;
  actual lane margin minimum .02415m, rear clear) but fail second body
  clearance exit. The identical first_reacquire prefix + frozen v21
  baseline continuation reaches original goal [3.54324,.06834],
  error .088837m, 8180 substeps (16.36s physics), 15 stable controls,
  peak edge .775874m, zero tall contact. No hold/reacquisition happened
  on this seed: selected case demonstrates **selective feedback +
  continuation choice**, not a demonstrated reacquisition retry. Exact
  native replay `assets/terrain_first_gap_reacquire_v30.mp4` (17.34s,
  289 frames 640×360, sidecar exact native receipt) is this supplemental
  actual test success, not overall promotion.
- **Seed30221, low friction**, baseline/v27 lower both complete first
  passage then second body-clearance exit. Selective feedback and main
  first_reacquire take identical successful routes with 4630 first
  substeps, 19 near-edge guard controls, first min margin .07031m;
  8270 total physical substeps (16.54s), goal [3.54715,−.03690],
  error .064457m, 15 stable controls, peak edge .750571m, zero tall
  contact. Supplemental frozen baseline continuation instead fails
  second-body clearance. The paired outcome underscores dependence
  on actual post-first-passage state/continuation; cannot choose a
  continuation retrospectively per test seed.

No victim detection or real-robot claim. The demonstrations show selected
native feasibility cases only, not a robust or approved navigation policy.

The second exact native replay `assets/terrain_first_gap_feedback_v30.mp4`
is seed30221 first_feedback (17.52s rendered, 292 frames 640×360).
Both video sidecars have exact_native_receipt=true, and domain, status,
first status, native substeps, goal distance, final xy, contact/body
edge and first_feedback diagnostics were independently compared
against original archived test receipt. Both MP4s fully decode.
The renderer asserts full actual native receipt equality before export.

## Reproduce and audit

Use pinned public asset fetch and verified frozen reference checkpoint
through existing repository setup. Dedicated cache recommended.
Pilot and revision must be run separately on the development seeds
before any new locked test; archived development receipts both retained.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training_public.terrain_first_gap_v30 --cache .asset_cache --out /tmp/first_gap_v30 --workers 3 --split pilot
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training_public.terrain_first_gap_v30 --cache .asset_cache --out /tmp/first_gap_v30 --workers 3 --split dev
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training_public.terrain_first_gap_v30 --cache .asset_cache --out /tmp/first_gap_v30 --workers 3 --split all
# Supplemental continuation frozen independently of test outcomes.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training_public.terrain_first_gap_handoff_v30 --cache .asset_cache --out /tmp/first_gap_v30 --workers 2
python -m unittest discover -s tests -p 'test_terrain_first_gap*v30.py' -v
MUJOCO_GL=egl python -m training_public.terrain_first_gap_demo_v30 --arm reacquire_baseline_handoff --seed 30203 --out /tmp/reacquire_v30.mp4
MUJOCO_GL=egl python -m training_public.terrain_first_gap_demo_v30 --arm first_feedback --seed 30221 --out /tmp/feedback_v30.mp4
```

All native main/supplemental per-seed receipts and development first-only
traces are compressed XZ files under `evidence/first_gap_v30/`. Main
summary stores exact per-domain, fixed/irregular, all-attempt and common
numerically-valid stats, strict gate results and each invalid numeric
artifact. Supplemental receipt checks separately verify exact shared
first-reacquire prefix and setup, outcome totals, numeric common subset,
physical-substep accounting, paired successful examples, retained pilot
and development budgets. 6 focused unit tests pass (2 original main
and 4 supplemental), no test weakening.
