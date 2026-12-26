# v0.6 regression replay: contact, slip and common-state interventions

All cases are **diagnostic replays of previously observed v0.5 seeds**, not independent held-out trials. 15 original replays and eight additional common-state branches, with 7,341 native 50 Hz contact/pose samples. Used the v0.4 contact-point Jacobian (loaded foot >5 N) and measured static strip contact load. Each original terminal status, step count and x/y position matched its old receipt to 1e-9 m.

## Exact regression results

| Study, seed | Old reference | Candidate | First loaded strip nonfoot contact (reference → candidate) |
|---|---|---|---|
| Learned residual, fixed 5603 | Stall 2.148 m | Fall 2.289 m | x1.13 → 1.13 m; slip 0.03→1.87 m/s |
| Decoupled guide, fixed 5365 | Stall 2.089 m | Fall 2.764 m | x1.14→1.11 m; load 48.0→17.5 N |
| Learned residual, perturbed 5616 | Fall 2.232 m | Exit 1.718 m | x2.10→1.66 m |

Fixed 5601 and 5364 are controls selected from existing successful results. These observations alone cannot establish cause: the candidate may reach farther hazards. The two fixed failures have different contact histories; do not infer a common mechanism.

## Common-state branches

At the reference's first crossing of x≥1.75 m and x≥1.95 m, capture full MuJoCo integration state, same randomized geometry, reference observation/action histories, course-integral state, progress and stall counters. Restore *both* reference and candidate into fresh identical environments; reset candidate's residual filter to zero. The physics snapshot is identical before continuation, but derived MuJoCo contact/solver caches are recomputed via mj_forward. This is a **new matched-state intervention**, not an exact continuation of the uninterrupted prior rollout. A unit/native test verifies two restored same-controller copies are identical through continued physics.

| Seed | Start threshold | Reference | Candidate |
|---|---:|---|---|
| 5603 | 1.75 m | Stall 2.147 m | Fall 1.979 m |
| 5603 | 1.95 m | Stall 2.091 m | Stall 2.042 m |
| 5365 | 1.75 m | Success 3.254 m | Success 3.256 m |
| 5365 | 1.95 m | Success 3.256 m | Success 3.253 m |

For 5603 at x≥1.75 m the residual still leads to a fall despite starting from the same reference state; first sustained slip magnitude is .36→.66 m/s and later sustained tilt contact load 147.4→260.2 N. At the other start both stall, demonstrating state-dependent outcome. For 5365 both branches complete from each matched start; the original fall is **not** reproduced by simply switching guidance at these positions. The observed result supports path/state sensitivity but does not prove whether earlier gait history or restored solver cache is decisive. For 5616 the residual exits after earlier strip load and large lateral excursions; boundary risk remains a separate concern.

No test seed reused for promotion. These traces motivate measured roll/pitch, loaded-leg slip and nonfoot contact risk in the next policy, not a claim that thresholding these signals guarantees a safe gait.

## Reproducibility

```bash
python -m pip install -r requirements-residual.txt
python -m benchmark.fetch_assets
python -m training_public.terrain_regression_v06 --output training_runs/regression_v06
```
The pinned 235D reference is fetched and hash-verified separately. v0.5 numeric weights are unchanged. [Full paired diagnostics and position bins](../evidence/terrain_regression_v06.json) · [50 Hz trace CSV.gz](../evidence/terrain_regression_v06_traces.csv.gz) · [Measured diagnostic plot](../evidence/terrain_regression_v06.svg). All data are public native simulation, no real-robot validation.
