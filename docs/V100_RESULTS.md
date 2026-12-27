# v100 — qualify stopped capture on flat terrain

The prior v97–98 480-control simple trial timed out even without actuator
degradation. We establish a new qualification protocol; it is not comparable
as a success-rate improvement over that shorter budget. Starting at the
normal pose, disable only the original tall boxes and raised strips before
simulation begins (flat-only ablation). Keep original motor, collision,
body-envelope and numeric constraints. Use a fixed 650-control (13s) deadline
for all arms, 3.25m displacement target, ±.18m position tolerance, 15 consecutive
controls at <.12m/s, |yaw|<.2rad and upright>.92. Stop criteria are measured
post-step, and no physical state is reset after time zero.

Development: six fresh nominal seeds, three arms; old .42m/s cap, .50m/s
cruise cap, and .50m/s with terminal capture hysteresis. Every arm 6/6 strict
valid success. A fixed tie-break selects cruise PD from the two candidate
arms. Independent test: eight new seeds each under nominal and low friction,
paired old and cruise. No retuning on test.

| Domain | Old / cruise valid success | Mean duration old / cruise | Mean final X error old / cruise |
|---|---:|---:|---:|
| Nominal | 8/8 / 8/8 | 10.258 / 8.360 s | .1114 / .0925 m |
| Low friction | 8/8 / 8/8 | 10.173 / 8.258 s | .0834 / .0893 m |

All 50 attempts valid, 228,580 native 2ms steps, no falls, exits or tall-box
contacts (boxes are absent). Both baseline and selected qualify under the
new flat-only contract. Cruise reduces mean time 18.5% nominal and 18.8% low
friction, not a full-course result. No use of a faster flat policy in the
locked v102 original course; that comparison keeps the old reference gait
and v32/v37 control sequence. See [receipts](../evidence/entry_v100/v100_summary.json).
