# v53: continuous post-step control calibration

After the original strict local step only, a bounded smooth ramp reduces
positive forward demand initially to at least 0.10 m/s and returns toward
the unmodified command across 30 controls (0.60s). Early-center adds a
bounded lateral correction toward the corridor midpoint over 40 controls
(0.80s). Reverse demand is preserved. Existing v40 hard limits, original
joint and body histories and frozen walking policy are preserved; if
measured support, nonfoot load or envelope is invalid, abort the modification.
This is high-level command modulation, not interpolation of body pose,
not a learned controller. All scored starts are normal origins.

Matched fresh development: 144 routes, 735,156 native 2 ms steps, 24 common valid unique seeds.

| Arm | Goal | Exits | Falls | Contacts | Valid | Strict step | Actual modified | Modified goals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|old_reverse|2/24|14|2|2|24|0|0|0|
|v40|2/24|18|2|0|24|0|0|0|
|early_strict|4/24|16|2|1|24|1|0|0|
|v40_ramp|2/24|18|2|0|24|0|0|0|
|early_ramp|3/24|17|2|1|24|1|1|0|
|early_center|4/24|16|2|1|24|1|1|1|

Development winner: **old_reverse**; new mode **early_center**
frozen from development. The selection first requires actual active
modification where such a new arm exists, then numerical/risk/full-goal
ordering. No gradient training. Each mode's measured joint targets,
tracking/foot loads and instantaneous margins are in the raw traces.
