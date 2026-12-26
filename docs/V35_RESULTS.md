# v35 — low-friction success-conditioned slip-context command selector

**Experimental, not promoted.** The v33 outward body clearance failures motivated adaptive high-level command profiles, not new joint targets. Every trial uses original normal-start MuJoCo state and the frozen native rough-reference gait, exact first entry/rear-clear/stable dwell, unchanged lower second/goal continuation and time budgets. No test tuning, no domain label at inference, no pose reset during course.

## Matched native experiment
Train: 18 layout seeds (10 low-friction and two each of the other four domains), six arms =108 attempts / 588,020 native 2ms substeps. Profile0 is exact frozen v32: identical first-trace SHA and final status on all 18 training layouts. Baseline is v14 first prefix + v27 lower continuation (not old v21 full-course arm). Three changed profiles use measured contact-point tangent speed at >5N loaded ground contact, body outward speed and envelope clearance. Profile1 gently reduces forward speed and lateral damping; profile2/3 add stronger measured-risk-dependent correction and inward bias up to 3.5/5.5cm. All profiles preserve first stop and entry-reacquire commands. The learned choice occurs once after approach using nine measured history summaries, no friction coefficient or test label. See model card for exact fit and fallback.

|Train arm|First pass /18|Actual goal /18|Low-friction first /10|Low-friction goal /10|Contacts / exits / falls|
|---|---:|---:|---:|---:|---:|
|Baseline|8|3|6|2|3 / 6 / 3|
|v32|11|2|7|1|2 / 8 / 0|
|Profile0|11|2|7|1|2 / 8 / 0|
|Profile1|7|1|5|1|4 / 8 / 0|
|Profile2|4|1|1|0|2 / 4 / 1|
|Profile3|2|0|1|0|1 / 5 / 0|

24 numerically valid first-success profile references, 10,851 actual native controls, stored continuous exact integration-state chains with command/action/substeps; 48 compact NPZ files. Only ten distinct layout-level matched success-preference labels actually used to fit the model; class counts 5/3/2/0, four changed low-friction winners. Example train 350048: frozen first timeout→profile1 first pass (second timeout), 350040 frozen second timeout→profile1 actual goal. These are training outcomes, not independent results. Common numeric valid train layouts17/18 (350041 profile1 peak 651424.0N; 350041 profile3 peak 651346.8N; all counted).

## Frozen independent evaluation
Validation: 8 new layouts incl4 low-friction, 24 full courses, 141,999 native substeps. Test: 14 newer layouts incl6 low-friction, 42 full courses, 239,611 native substeps. All labels/model frozen before these. Same exact initial setup for arms.

|Split / arm|First pass|Goal|Low-friction first|Low-friction goal|Contacts / exits / falls|Numeric valid|
|---|---:|---:|---:|---:|---:|---:|
|Validation baseline|3/8|1/8|2/4|1/4|2/3/0|8/8|
|Validation v32|5/8|1/8|3/4|1/4|0/5/0|7/8|
|Validation learned|5/8|0/8|3/4|0/4|1/5/0|7/8|
|Test baseline|6/14|2/14|3/6|2/6|0/9/1|14/14|
|Test v32|8/14|4/14|5/6|3/6|2/6/0|14/14|
|Test learned|8/14|4/14|5/6|3/6|3/4/0|13/14|

Common numeric-valid validation7: baseline3/1, v32 4/1, learned4/0 (first/goal). Common test13: baseline6/2, v32 8/4, learned8/4. Regressed contacts (2→3 test) and numeric eligibility (14→13); no aggregate progress over v32, failed strict risk/goal gate both splits.

Actual selected active learned test352042 low-friction profile1: 320 changed commands, successful goal distance .058542m (v32 second exit, generic baseline also goal). Counter-example 352043 profile2: v32 goal→second exit. Other three learned test goals involved profile0, thus **only one active changed-profile full success**, not four. Test352045 profile1 numerical-invalid high contact spike648,887.1N; validation351041 v32 and profile0 same 651,488.0N spike. Neither interpreted as real hardware contact loads. These remain in denominators and receipts. Other domains test learned nominal first/goal1/1 of2, mass_high1/0, strip_high0/0, combined1/0; no claim of generalization.

## Reproduction
```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m training_public.terrain_slip_selector_v35 --out /tmp/v35 --split train
python -m training_public.terrain_slip_selector_v35 --out /tmp/v35 --split validation
python -m training_public.terrain_slip_selector_v35 --out /tmp/v35 --split test
python -m unittest discover -s tests -p 'test_terrain_slip_selector_v35.py'
```

Receipts in `evidence/slip_selector_v35`: exact compressed train stream is split into 800kB pieces (ordered SHA index `train_index.json`); concatenate in index order before XZ decompress. Full locked validation/test compressed JSONs, actual native contact histories for command profiles and exact first trace hashes; profiles' successful first-pass integration chain archives have SHA and sample counts per file. All failed trial outcomes remain. Native records can be regenerated using fixed seeds; cross-runner bitwise reproducibility is not promised. Unit test verifies archive bytes, contiguous state chains/substep counts, matched v32/profile0 first-trace equivalence on archived train runs, disjoint heldout seeds and safe model loading. 2/2 tests passed.

Selected native replay: [video](../evidence/slip_selector_v35/active_low_friction_goal_demo.mp4) and [exact receipt](../evidence/slip_selector_v35/active_low_friction_goal_demo.json). Silent 17.34s, 7,930 native physics steps; matches the original locked receipt exactly on this runner.
