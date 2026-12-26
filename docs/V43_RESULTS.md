# v43: actual second-strip PREPARE failure audit

This is an unchanged v40 profile-0 diagnostic, not another training result.
Seven previously observed intervention courses are replayed from the normal
origin. All seven match stored first, second and goal trace hashes, status and
native step count on this machine (48,385 native 2 ms steps). No restored state,
oracle label or adjusted safety threshold is used.

Source: `training_public/terrain_prepare_recovery_v43.py`;
evidence: `evidence/prepare_recovery_v43/diagnostic_v40.json.xz`, including
actual per-control support loads, foot positions, terrain ray height, COM,
barycentric support, speed, posture and envelope margins. The derived
`diagnostic.json` reports overlapping failures, not mutually exclusive causes.

| Previous seed | Initial supports excluding selected foot | PREPARE controls | Ready controls | First hard guard / outcome |
|---|---:|---:|---:|---|
|40000 nominal|3|30|6|none; strict step (course timeout)|
|40022 low friction|2|33|0|outer margin|
|40200 nominal|3|42|0|support timeout|
|40222 low friction|2|20|0|inner margin; subsequent route succeeds|
|40260 strip high|2|42|0|support timeout|
|40424 low friction|2|42|0|support timeout|
|40480 combined|3|31|0|upright|

40424: three non-selected supports were never achieved during any of 42
PREPARE controls, and nonfoot contact remained above 52.34 N; the support
triangle was invalid at 33 controls. 40480: upright fell from 0.9801 to
0.85446 at the first hard guard. Nonfoot force was already 31.35 N at onset;
the controller lost two of its three other supports at the terminal sample.
The two distinct failure mechanisms should not be treated as a swing-height
problem. In both cases no LIFT happened.

The old selected observations are diagnosis only; calibration and locked
test use new nonoverlapping route IDs. The geometry/force observations are
simulation measurements, not validated physical sensors on real Go2.

Additional geometric evidence: the 40424 other-foot triangle starts at only
0.0044 m² (successful 40000: 0.0512 m²). The unloaded rear foot is about
59 mm above the ray-derived contact height initially and still 10 mm above
it at timeout, with zero measured load. 40480 starts with 0.0341 m², ends
0.0254 m², and two nominal support feet fall below the 5 N load criterion.
A barycentric value alone is ill-conditioned for very small triangles;
future work must audit physical support area and actual foot placement, not
only redistribute body position within a degenerate triangle. Ray estimates
are geometrical indicators, not measured penetration or guarantees of contact.

[Measured gate traces](../evidence/prepare_recovery_v43/prepare_gate_traces.svg)
compare the successful local preparation and two independent prior failures.
