# v99 — locked full-course joint-tracking and retention test

[Wang preprint](https://arxiv.org/abs/2612.40820) motivates the separation of
plant response, online tracking correction, action selection and capability
retention. Go2 experiment code is independent. This is a strictly simulation
study with ideal course geometry/odometry; no deployment or hardware claim.
Unlike the v42 second-phase reference-action edit, the v97–99 audit modifies
only the actuator PD computation and keeps the frozen policy history intact.
No intervention on default entry points; no new trained weights.

## Full original course (no obstacles removed)

Eight independent normal-start seeds 97400–97407 (four fixed, four irregular),
matched nominal and low-friction physical conditions, three gain factors
and three arms. 144 complete attempts / **539,977 native 2 ms steps**.
All entries retain original corridor limits and stable final goal capture.
Each table cell has 8 attempts. Goal counts require numeric validity; contact,
exit and fall counts are all attempts. First-pass counts are raw stage counts.

| Domain / Kp scale | Frozen first / goal | Known gain first / goal | Measured lead first / goal | Frozen / oracle / blind valid |
|---|---:|---:|---:|---:|
| Nominal / 1.00 | 4/2 | 4/2 | 6/1 | 8/8/7 |
| Low friction / 1.00 | 3/1 | 3/1 | 4/2 | 8/8/7 |
| Nominal / 0.85 | 0/0 | 1/1 | 0/0 | 8/7/8 |
| Low friction / 0.85 | 0/0 | 4/2 | 0/0 | 8/7/8 |
| Nominal / 0.70 | 0/0 | 0/0 | 0/0 | 8/8/8 |
| Low friction / 0.70 | 0/0 | 1/0 | 0/0 | 8/7/8 |

At 0.85, the capped known-gain oracle shows a limited existence proof: 3/16
strict full goals vs 0/16 frozen, but 2 numeric-invalid attempts. At 0.70
there is no valid goal from any arm. Blind measured-lead produces no degraded
gain first-gap passes (0/32), despite reducing mean joint tracking RMS across
both gains and physical domains. At nominal gain the pooled goal count is
3/16 for both frozen and measured lead, yet **all three original successful
pairs are lost** and three different seeds succeed. A pooled count masks
complete paired capability loss. Numeric-invalid blind results at nominal
gain are two; both belong to seed 97403, not independent layouts.

The gate was fixed before the full cohort began: >=1 extra goal at both
perturbed gains, nonregression in each domain/gain risk and numeric-valid
count, and every unperturbed paired success retained. The oracle is ineligible
for promotion. **Gate fails** (zero net degraded gain goals; paired nominal
retention fails; several risk/numeric strata regress). Keep default unchanged.
The unchanged-controller v37 receipt and instrumented gain=1 frozen receipt
at 97400 are exactly equal after removing the audit metadata/arm label.
Original force/speed clipping is not bypassed; audit records a 23.5 Nm upper
bound for all applied motor commands. All substep counts are exact.

Five numeric invalid full runs at seed 97403 are retained: aggregate computed
contact peaks ~649–651 kN, simulation artifacts, not measured robot forces.
A sixth numeric-invalid run occurs in the independent simple v98 strip cohort.
Do not remove them to claim safety. See [all receipts](../evidence/actuation_v97),
[summary](../evidence/actuation_v97/v99_summary.json) and [predeclared decision](../evidence/actuation_v97/v99_decision.json).

## Three-stage consolidated result

v97: 48 simple diagnostic attempts / 196,724 substeps; v98: 108 independent
simple attempts / 426,267; v99: 144 full courses / 539,977. Total **300 native
attempts / 1,162,968 substeps**, 294/300 numerically valid. A route attempt is
not a unique layout; only v99 is the full original course. No gradients.
Tracking diagnostics point to the remaining problem before or during first
obstacle admission rather than exclusively the previously studied second-strip
handoff. Do not train a residual policy merely to compensate the observed
joint error. Next priority: first-gap admission and geometry-aware trajectory
choice, with actual load/slip measurements and a qualified 3.25m flat capture
baseline; if a motor-identification method is studied, assess identifiability
separately before using it for online adaptation.

Reproduce (fresh output directory, pinned reference fetched according to lock):
```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m training_public.terrain_actuation_v97 --out /tmp/go2-v97-99 --workers 6
python -m training_public.terrain_actuation_gate_v99 --out /tmp/go2-v97-99
python -m unittest tests.test_terrain_actuation_v97 -v
```
