# v102 — full original course, locked independent stage attribution

Native first pass uses frozen v32 or selected v101 pre-pose-support guard;
second and goal use unchanged v37 recovery controller. Original tall boxes,
raised strips, all route deadlines and physical constraints retained. No
motor gain oracle, no new weights. Independent 32 seeds (8 per domain, half
fixed and half irregular), matched physical setup, 64 complete routes,
326,638 native 2ms substeps. All goals below require numeric validity.

| Domain | First qualified frozen / gated | Full goal frozen / gated | Contact / exit / fall per arm | Valid per arm |
|---|---:|---:|---:|---:|
| Nominal | 7/7 | 2/2 | 0/5/0 | 8 |
| Low friction | 2/2 | 1/1 | 3/2/0 | 6 |
| Mass high | 2/2 | 1/1 | 1/6/0 | 8 |
| Combined | 2/2 | 0/0 | 1/6/0 | 8 |
| Total | 13/13 | 4/4 | 5/19/0 | 30 |

4 numeric-invalid runs (two matched low-friction seeds, numerical artifacts
~651kN aggregate force) remain in denominator. No extra first pass or full
goal. All 4 original goal successes retained but **31/32 first traces exactly
identical**. One actually modified command (seed 102005, 1 control) preserves
a first pass but still fails the second by body-envelope exit. The candidate
is essentially inactive, not a learned robustness gain. The predeclared gate
requires strict first and full goal gains, per-domain risk/numeric/first
nonregression and paired retention; it fails. No promotion on any route.

## Posthoc failure localization, frozen arm only

Of 18 raw first-stage failures, 17 have valid numerics for the entire route.
Using actual x envelope from the v33 terminal receipt (not merely its phase label), 1/17 stops before the
first actual box overlap, 14/17 while the robot envelope overlaps the box,
and 2/17 after rear clearance. 14/17 = 82.35% overlap-stage failures. The
valid overlap failures contain 10 body-envelope exits and 4 tall-box contact
stops. The limitation is predominantly observed during passage, not before
admission. The stage histogram is descriptive, not causal proof of slip or
support deficiency; the protocol retains raw failed trials and does not
post-select a successful scene. See [stage audit](../evidence/entry_v100/v102_stage_audit.json).

## Batch and next decision

v100 50 flat attempts / 228,580 steps; v101 48 first-only attempts / 189,967;
v102 64 original full attempts / 326,638. **162 native attempts, 745,185 native
2ms steps, 155/162 numerically valid.** Only v102 consists of full-course
tests. Flat baseline is qualified under the new 13s budget; the pre-contact
controller is not promoted. Next research direction should be an overlap
phase, physical closed-loop contact/velocity response diagnostic (e.g.
matched actual lateral motion response relative to commanded motion, with
foot load, slip and yaw), before choosing any new correction. No more
pre-admission threshold tweaks without observed activations. Consider a
natively measured action-response model on short independent segments,
verify prediction over persistence and require matched stage/goal gains.
No claims about real disaster rubble, victim detection, or hardware.

Reproduce:
```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m training_public.terrain_entry_v100 --out /tmp/go2-v100-102 --workers 6
python -m training_public.terrain_entry_audit_v102 --out /tmp/go2-v100-102
python -m unittest tests.test_terrain_entry_v100 -v
```
[Raw simulation receipts](../evidence/entry_v100) · [Summary](../evidence/entry_v100/v102_summary.json) · [Gate](../evidence/entry_v100/v102_decision.json).
