# v151–153 • Frame calibration and a sampled geometric certificate

**Result: 0/72 isolated 9 cm trials passed the existing strict endpoint.**
We kept all dynamics, the v150 entry stance region, the real physical strip,
the actual-contact classifier and the previously frozen physical and transfer
guards. All 72 normal-origin trials were numerically valid, stopped fail-closed
at the first FL exit at step 2100, and had zero nonfoot force; all had actual
incoming support confirmed. None reached the end of the fixture. The RR side
contact remains. This is not a whole-course or hardware result.

| Phase | Matched groups / arms | Native 2 ms steps | Outcome |
|---|---:|---:|---|
| v151 design | 8 × region vs FL x only | 33,600 | 0/16 strict |
| v152 validation / z calibration | 8 × region vs x vs x+z | 50,400 | 0/24 strict |
| v153 certificate cohort 1 | 8 × region vs x+z | 33,600 | 0/16 strict |
| v153 certificate cohort 2 | 8 × region vs x+z (fresh) | 33,600 | 0/16 strict |
| Total | 72 | 151,200 | 0/72 strict, 72 transfer rejects |

No gradient updates. 3,024,000 usual all-leg distance queries, with 17,280
additional native distance queries for the certificate samples (32 trials ×
108 samples × 5 collision geometries); 293,760 candidate-axis evaluations,
not integration. 8,640 chosen projections can be independently recomputed
from archived centers, rotations, sizes and axes for cohort 2, all matching
to the recorded numerical precision. Cohort 1 lacks the extra transforms and
is included as development evidence, not as independent transform replay.

## Frame-target calibration does not fix the frozen gate

The 9 cm isolated original second-strip shape is translated to center x=1.0,
half-length .22, height .09. The whole original course is untouched.
All trials retain entry_x=.708 and hard planned entry region, six-second
command cutoff / 6.72 s native budget, 24 ms MPC, 3 SQP/100 QP, 23.5 Nm and
30 rad/s limits, unchanged actual force/fall/terminal and transfer thresholds.

v151 changed only FL far-side frame x minimum from 1.332 to 1.392, leaving
other feet unchanged. v152 adds a virtual optimizer frame-height offset
.009 m on FL far-side floor stance, tapered to zero at the swing apex. It
does **not** change the ground, the strip, the physical target semantics,
base-height reference, or actual-contact interpretation. FL offset also
persists on subsequent far-side floor references in the candidate.

On v151 design, old minimum FL nonfoot bound interval across trials was
0.022–1.212 mm (region) and 0.103–1.106 mm (x-only).
Exact sphere edge min worsened 9.034 → 5.007 mm. FL requested torque max
16.142 → 19.277 Nm; RR side-loaded samples 16 → 20. Actual aligned FL
frame minus predicted-frame x range −20.399 to −8.360 mm changed to
−23.884 to −12.109 mm. The optimizer x translation is not a cure for tracking.

v152 x+z raises the old minimum nonfoot bound to 1.350–1.835 mm on that
cohort, still far below 5 mm. Actual exact sphere edge min 5.247 mm versus
9.033 mm for region and 5.002 mm x-only. Aligned same-stage actual frame
deficit worsens to −30.609 to −12.118 mm. No strict or endpoint improvement.
We do not select it as a qualified controller.

## Why a small world-axis AABB gap is not necessarily a small true clearance

A world-axis AABB is a valid but often weak lower distance bound. The calf
cylinder is rotated relative to the strip, and an AABB can approach the
strip while the actual solid stays more distant. A positive raw native
distance is diagnostic only: the same cylinder/box queries also sometimes
return zero with a mathematically disjoint pair.

For convex primitives A,B and any unit vector u, the distance between their
orthogonal projections is a lower bound on Euclidean separation:

`max(0, |u·(c_B-c_A)| - h_A(u) - h_B(u)) <= dist(A,B)`.

For a cylinder, the centered support radius is
`r*sqrt(qx²+qy²) + half_length*|qz|`, where `q=R^T u`.
For a box it is `sum(size_i*|q_i|)`, for a sphere its radius.
The implementation uses 17 candidate axes (native closest-point direction,
center displacement, each object's axes and the nine cross-products),
subtracts 1e-10 m floating-point slack, and chooses the largest **independently
computed** nonnegative projection bound or the old AABB bound. It never
trusts a native positive distance as the proof. Exact sphere-box signed
distance is independently computed as in v141. For all trial arms we keep
the actual load, early-manifold and side-contact predicates unchanged.

This diagnostic was applied to every 2 ms sample in the **observed first
FL exit decision window stages 166–174**, never to an unobserved continuation.
We retained the old actual gate; it still rejects all 32 diagnostic trials.
The separately computed sampled geometric + actual-support predicate would
satisfy the unchanged 5 mm requirement on both fresh cohorts:

| Cohort / arm | Old actual gate | Diagnostic conjunction | Min certified nonfoot | Min certified FL prefix | Min exact sphere edge |
|---|---:|---:|---:|---:|---:|
| 15300 region | 0/8 | 8/8 | 5.132 mm | 5.132 mm | 9.033 mm |
| 15300 x+z | 0/8 | 8/8 | 24.055 mm | 5.254 mm | 5.254 mm |
| 15350 region | 0/8 | 8/8 | 5.208 mm | 5.208 mm | 9.035 mm |
| 15350 x+z | 0/8 | 8/8 | 24.158 mm | 5.252 mm | 5.252 mm |

Across all 17,280 queries, 859 geometry samples had old AABB below 5 mm
while the new independently certified lower bound was >=5 mm; 344 native
zero distances were accompanied by positive certified separation. For
positive native distances, no projected bound exceeded the native estimate
in these data. This is not proof between sample instants, nor does it prove
future steps, contact feasibility beyond the observed window, or real-world
safety. The old condition remains enforced; 32/32 is **diagnostic**, not
release success. In x+z, the bottleneck shifts quantitatively to the exact
foot sphere, with <0.3 mm worst additional margin above the decision reserve.
Region had a similarly narrow 0.13 mm nonfoot reserve.

The next question is whether a *prospective* separately audited proof-based
transfer condition with the same 5 mm physical clearance and frozen actual
contact predicates can qualify a new, fully observed continuation. Keep the
old literal AABB comparison in every report, treat unsupported shapes or
invalid arithmetic as fail-closed, and do not promote based on the sampled
diagnostic alone. First compare the baseline region and x+z on fresh matched
trials, with both old and proof-based evidence. Other legs, RR entry side
loads, complete rear clearance and terminal settling remain separate risks.

## Reproduce
Use pinned upstream SSQP v0.3, public assets and the same environment as
v150. Each command writes compressed actual per-run receipts and compact
native per-leg min-witness arrays (full-query SHA, index, count and all
Foot centers/loads retained).
```bash
python -m training_public.terrain_exit_frame_v151 --upstream ../ssqp_upstream --cache ../.asset_cache --split design --out evidence/terrain_v151_design
python -m training_public.terrain_exit_frame_v151 --upstream ../ssqp_upstream --cache ../.asset_cache --split validation --variants region fl_frame fl_frame_z --out evidence/terrain_v152_validation
python -m training_public.terrain_exit_frame_v151 --upstream ../ssqp_upstream --cache ../.asset_cache --split certificate --variants region fl_frame_z --out evidence/terrain_v153_certificate
python -m training_public.terrain_exit_frame_v151 --upstream ../ssqp_upstream --cache ../.asset_cache --split certificate2 --variants region fl_frame_z --out evidence/terrain_v153_certificate
python -m training_public.terrain_exit_frame_audit_v153 evidence/terrain_v151_design evidence/terrain_v152_validation evidence/terrain_v153_certificate
python -m unittest discover -s tests
```
The current implementation archives geometry transforms for both prospective
certificate runs; the historical cohort-1 archive predates transform logging.
Decision result and native steps are unchanged. References: [SSQP paper](https://arxiv.org/abs/2612.38079),
[SSQP upstream](https://github.com/upatras-lar/ssqp). This experiment applies the
paper's contact-model debugging approach, not a reproduction of the authors'
hardware evaluation.

CI portability note: the first remote unit run failed only on bitwise equality
of the recomputed floating-point residual (0 locally versus 1.11e-16 m on
the runner). The residual check uses its existing 1e-10 m numerical tolerance;
all archived counts, physical predicates and measured margins are unchanged.
No experiment rerun, control change or altered clearance threshold.
