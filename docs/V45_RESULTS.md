# v45: independently locked whole-course falsification

The selected new v44 center candidate is compared against v40 and v37
reverse recovery. Fresh seed sets: 12 validation routes and 24 independent
test routes for each arm, 108 matched normal-origin courses. Every locked
course is numerically valid. All first prefixes match exactly. All-attempt
and common-valid metrics are therefore identical for each locked split.

| Split | Arm | Whole goals | Second passed | Contacts | Exits | Falls |
|---|---|---:|---:|---:|---:|---:|
|validation|v37 reverse|2/12|2|1|9|0|
|validation|v40|1/12|1|1|10|0|
|validation|center|1/12|1|1|10|0|
|test|v37 reverse|5/24|6|1|9|3|
|test|v40|3/24|4|1|11|3|
|test|center|3/24|4|1|11|3|

First passage is 6/12 and 15/24 for every arm respectively. Test low friction
is 3/8 for reverse and 2/8 for both contact controllers; mass-high is 1/4
versus 0/4 each. No center intervention reaches LIFT (0/2 validation and
0/7 test), nor does v40. Center spends 85 vs 66 PREPARE controls in validation
and 210 vs 172 in test, and changes some timeouts into hard-guard aborts.
Zero strict-step gain despite additional controls. It does not meet the
original goal and every-domain/family risk gate against either comparator.
No default-path promotion, no new learned checkpoint, no hardware claim.

Across v43–45: 7 exact diagnostic replays, 72 fresh development runs,
36 validation and 72 test runs; 187 normal-origin courses and 1,098,616
measured 2 ms MuJoCo substeps. Do not interpret the 187 courses as 187
independent terrain seeds. Each matched arm shares the same start and domain
on 54 fresh route seeds; the 7 diagnosis seeds were seen earlier.

## Recommended next experiment
Stop simply extending PREPARE and shifting the unmodified triangle.
In 40424, the initial triangle is near-degenerate, so redistributing center
of mass alone cannot restore a stable support polygon. Future work should
first screen whether the other support foot can physically move to a feasible
new ground contact (as opposed to repeatedly pressing its existing world
anchor), with independent geometric area/clearance and contact force
diagnostics. Keep the original upright, envelope, motor, contact and
whole-route bounds. Build a native reference set from diverse fresh physical
failures; require actual three-support stability before any swing.
If no reference safely reacquires support, stop model training and retain
reverse recovery for this regime.

## Reproduction
```bash
python -m training_public.terrain_prepare_recovery_v43 --out evidence/prepare_recovery_v43 --workers 3
python -m training_public.plot_prepare_audit_v43 --out evidence/prepare_recovery_v43/prepare_gate_traces.svg
python -m unittest tests.test_terrain_prepare_recovery_v43 -v
```
Assets are fetched with existing locked sources. Archive contains all
matched route rows and actual guard traces, not just selected successes.
See [v43](V43_RESULTS.md) and [v44](V44_RESULTS.md).
