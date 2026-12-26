# v54: frozen independent handoff test

Frozen **early_center**, identical matched first prefixes. No restored physical
states. Native re-entry diagnostics are separate from full goal.

Validation: 48 routes, 224,048 native 2 ms steps, 12 common valid unique seeds.

| Arm | Goal | Exits | Falls | Contacts | Valid | Strict step | Actual modified | Modified goals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|old_reverse|0/12|6|0|1|12|0|0|0|
|v40|0/12|8|0|1|12|0|0|0|
|early_strict|0/12|8|0|1|12|0|0|0|
|early_center|0/12|8|0|1|12|0|0|0|

Independent test: 96 routes, 501,220 native 2 ms steps, 24 common valid unique seeds.

| Arm | Goal | Exits | Falls | Contacts | Valid | Strict step | Actual modified | Modified goals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|old_reverse|5/24|12|1|5|24|0|0|0|
|v40|5/24|14|1|4|24|0|0|0|
|early_strict|3/24|15|2|4|24|1|0|0|
|early_center|3/24|14|2|5|24|1|1|0|

Total v52–54: historical audit (not counted again) plus 288 new normal-origin
courses and **1,460,424 native substeps**. All-attempt and common-valid
strict original goal/risk gate: **False**. No default promotion.
No learned weights claimed.

Reproduce:
```bash
python -m training_public.terrain_step_handoff_v52 --out evidence/step_handoff_v52 --workers 3
python -m unittest tests.test_terrain_step_handoff_v52 -v
```
See [v52](V52_RESULTS.md), [v53](V53_RESULTS.md) and raw evidence under
`evidence/step_handoff_v52`.

Active paired test seed 54224: both early arms reach the same strict physical
step. Center modifies 38 commands and aborts the remaining ramp at its
original force/pose/support guard. Its first post-step effective target change
RMS is 0.083 rad vs 0.132 rad and max measured body speed over 20 controls
is 0.112 vs 0.277 m/s. The route still fails, now by tall-obstacle contact
instead of boundary exit. The lower transient is not a proxy for end-to-end
safety. Validation never activates this modification. Development seed 52060
completes with either unmodified early or early-center; simple ramp regresses.

Stop iterating this handoff family for now: three consecutive batches
(v46–54) did not pass whole-route gates despite measured local feasibility.
Shift the next investigation to support perception stress calibration and
scene-level generalization, or materially new route/terrain planning. Do not
fit a neural policy to two handoff activations and zero independent successes.

For 54224 the original reverse and v40 comparators both complete without
obstacle force and without activating a local step. Early-center aborts the
ramp at 60.89 N nonfoot load and later registers 796.72 N peak tall-obstacle
normal force. The early-step family itself is therefore also unnecessary
and harmful on this matched seed; do not promote based on reduction of
joint-target change alone.
