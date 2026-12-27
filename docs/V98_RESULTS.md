# v98 — blind tracking lead vs bounded known-gain compensation

This locked independent simple-scene cohort uses six fresh seeds, two
scene variants, three proportional-gain scales, and three arms. All gains
and correction constants were fixed before v97; no tuning on this cohort.
108 native attempts, 426,267 2 ms physical steps; 107/108 numeric-valid.
One numeric-invalid measured-lead raised-strip run remains in the denominator.

| Scene / gain | Frozen falls / exits | Known-gain falls / exits | Measured-lead falls / exits | Mean route joint RMSE (rad), F / K / M |
|---|---:|---:|---:|---:|
| Flat 1.00 | 0/0 | 0/0 | 0/0 | .227/.227/.213 |
| Flat 0.85 | 2/3 | 0/0 | 1/0 | .341/.240/.326 |
| Flat 0.70 | 6/0 | 0/2 | 2/4 | .387/.333/.381 |
| Strips 1.00 | 2/0 | 2/0 | 0/0 | .284/.284/.273 |
| Strips 0.85 | 2/3 | 0/0 | 1/2 | .378/.292/.347 |
| Strips 0.70 | 2/4 | 2/2 | 1/4 | .429/.351/.367 |

All arms have zero strict stopped-capture successes. The flat 0.70 known-gain
arm increases mean final forward displacement 1.368→2.841 m while reducing
falls 6→0, but two routes exit the body corridor; blind lead achieves 1.344 m
and 2 falls/4 exits. On raised strips under 0.70, mean forward displacement is
1.059/1.098/.996 m; both lower tracking RMSE arms remain unable to overcome
terrain/contact limitations. Tracking RMSE uses different trajectory lengths
and is descriptive, not a matched-time error estimate. This is evidence of
physical perturbation sensitivity and limits of the compensation mechanism,
not a claim of generalized stair-climbing ability.

Record: [summary](../evidence/actuation_v97/v98_summary.json). The full
normal-origin course with original tall boxes and strict goal capture is
assessed separately in v99. No controller promotion on these results.
