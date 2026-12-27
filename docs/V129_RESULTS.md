# v127–129: Original first raised strip, geometry-aware contact feasibility

**No traversal qualification. A reproducible shifted failure mechanism.**
Parent: experiment/v126-solver-budget-qualification
(`6685e249fba87fe5fa790cbbbe97da194dd06839`). The flat qualification
allowed this conditional *offline* single-strip test, not a deployment
or original-course claim. The new oracle sees the exact known strip
top/edges; this is not perception.

## Native physical contract and planner variants

Use the **original** Go2 XML, 2 ms implicitfast native physics, original
motor envelope 23.5 Nm / 30 rad/s, same startup/terminal four-foot plans,
measured-state warm start, HPIPM 3 SQP /100 QP, 24 ms planning/20 stages.
The physical first rubble strip is exactly the repository's first nominal
box (center x=1.0, y=0, half sizes .23,1.2,.025, top .05 m, x span
[.77,1.23]). The local fixture omits the taller boxes and other three
strips for **all** arms; the tested strip stays in place at its original
height/material throughout physics. Matched full initial integration
state/geometry/command hash across every group. Two original cold-start
joint configurations, normal and DEFAULT, ±.005 rad seeded deviations.
Four domains: nominal, friction x.65, base mass/inertia x1.15, combined.

Predeclared local shared 6.72s budget (not the prior flat 3.6s or
original complete-course budget), start at x=0, demand +.30m/s from
.6s to 6.0s, ramp 1m/s², terminal contact boundary stage260 (6.24s).
Strict original physical criteria: base z<.19/up<.55 fall, nonfoot
>=12N stop, force >10000N/nonfinite/warnings numeric invalid, original
whole-body collision envelope outside ±.8m stop. Local success requires
actual **whole rear collision envelope x > 1.25m throughout final .24s**,
final speed <.10 m/s and angular <.40 rad/s, steady upright >=.90
and >=50% tracking, <=10% max-iteration flags, no solver exception.
No risk threshold, condition or time budget loosened across arms.

- **blind**: v126 MPC believes the floor is flat even though the
  physical original strip is present; retains actual collision stops.
- **oracle_soft**: future stance targets choose ground before, strip
  top, or ground after using x-edge erosion .032m (.022m foot sphere
  radius + .010 reserve). A crossing swing lifts before horizontal sweep
  and only descends after planned sweep (phase .0–.2 lift/.2–.8
  horizontal/.8–1 lower, peak max endpoint/top + .03m). Each planned
  stance receives correct plane height and explicit per-contact
  `ContactConstraint.set_terrain(FlatTerrain(height))`; base target
  adjusts by planned stance mean height. This is a bundle of
  geometric references/plane/swing construction, not a single-variable
  ablation.
- **oracle_region**: same oracle contact target and swing plan, plus
  per-stage frame x/y bounds for planned stance feet, eroded top or ground
  region. The frame bounds are actually added **before model finalization**
  using the official API, toggled inactive during swing. All three
  arms have identically constructed dimensions; bounds disabled on blind
  and soft. Bounds constrain *predicted foot frames*, not the actual calf
  collider or leaked physical simulator positions.

Pinned external SSQP v0.3
[official source](https://github.com/upatras-lar/ssqp/tree/87cdbfa1991eeb8651b997b65ec46be87badccba),
[paper](https://arxiv.org/abs/2612.38079),
[terrain docs](https://lar.upatras.gr/ssqp/concepts/terrain/).
No external source/model assets redistributed. Paper author's
hardware results are not project results.

## v127 design and v128–129 independent diagnostic evaluation

| Split | Matched groups, all 3 arms | All actual attempts | 2 ms steps |
|---|---:|---:|---:|
| v127 design, seeds12700–12703 ×2 poses | 8 | 24 | 45,138 |
| v128 independent first cohort, seeds12800–12803 ×2 poses | 8 | 24 | 45,138 |
| v129 heldout, seeds12900/01,12910/11,12920/21,12930/31 ×2 poses | 16 | 48 | 90,281 |
| **Total** | **32** | **96** | **180,557** |

All native numerical states valid; zero gradient updates, zero
full courses. Design failed 0/8 in every arm; hence no candidate
was qualified. We freeze **all three** for diagnostic independent
replay, rather than cherry-picking the farthest design progress
or retrying with a relaxed force threshold. Additional exact contact
receipt and end-stage predicted-foot-frame observer were attached
for validation/test, after the design logs showed the need for
exact failure attribution; no controller or physics modification.
Design legacy logs have only sampled trace locations, not fabricated
exact contact receipts.

| Independent test (16 paired groups per arm) | Blind | Oracle soft | Oracle region |
|---|---:|---:|---:|
| Strict local success | **0/16** | **0/16** | **0/16** |
| Actual nonfoot contact stops | 16/16 | 16/16 | 16/16 |
| Other stops/falls/numeric invalid/solver error | 0 | 0 | 0 |
| Any physically loaded foot top contact | 0 | 16 | 16 |
| All four feet load strip top at some time | 0 | 16 | 16 |
| Actual final whole rear clear / settled | 0/0 | 0/0 | 0/0 |
| Root x at exact first physical stop, median m | .68545 | 1.01694 | 1.01635 |
| Last regularly sampled whole rear x, median m | .29727 | .64399 | .64473 |
| Peak nonfoot contact, median N | 38.77 | 121.10 | 116.51 |
| Peak nonfoot max N | 46.30 | 133.77 | 128.38 |
| Peak loaded-foot planar speed proxy, median m/s | 1.677 | 1.138 | 1.170 |
| Actual side-loaded foot samples (all native substeps) | 2793 | 434 | 396 |
| Eroded-edge loaded top foot samples | 0 | 4483 | 4411 |
| Planner constraint violation maximum (mixed units) | 31.105 | 0 | 0 |
| Planner stage gap p95 | .03323 | .02914 | .02781 |

In both oracle arms every paired test runs farther (last sampled root
progress increase median .3318/.3319m); **zero** paired success gain.
Design and validation repeat the same pattern, 0/8 each, all oracle
feet actually loaded at some point on top. Blind never loaded top.
The forelegs with blind plan ground contact snag on the entry edge;
oracles transfer onto the physical strip instead, but fail harder
on descent. This is not a safety or success improvement: nonfoot
load median roughly 3x higher. The physical guard stops as soon as
contact is observed after the 2ms step; it cannot prevent a force
spike within that step. The hard region did not solve the key
failure and is not inherently safer.

The recorded contact-target footprint remains only a model
prediction. Substep counts of foot loads at >1 N are repeated
temporal samples, not independent steps; top/side classifications
use contact normal |z|>.8. A predicted stance on a plane is not
proof of actual foot or calf clearance. The zero optimizer aggregate
constraint violation on both oracle arms is particularly important:
the model satisfies its chosen foot/contact constraints but actual
robot nonfoot collision still occurs in **every** route.

## Exact failure receipt: lower-leg collision at the trailing edge

This is the new insight beyond flat success.

All validation and test stop receipts record strongest nonfoot
force body/geometry and contact point (72 actual runs). On the blind
arm (24 total), FL calf vs original strip 12, FR calf 12; median
test contact x=.76970, z=.04927m (entry edge). For **both** oracle
variants (24 each), 24/24 strongest contact is FL calf vs original
strip. Test median contact x/z soft 1.22716/.04997m, region
1.22669/.05024m (trailing edge x1.23/top.05); median stopping time
~4.132/4.131s versus blind 3.024s. Examining actual descent:

| Test median | Oracle soft | Oracle region |
|---|---:|---:|
| FL planned target x (ground after strip) | 1.262 | 1.262 |
| Computed next-stage FL foot frame x | 1.26310 | 1.26737 |
| Actual FL sphere center x at stop | 1.24244 | 1.24218 |
| Actual sphere center x beyond strip edge | **.01244** | **.01218** |
| Predicted next-stage x − actual x | .02020 | .02503 |

Actual toe/sphere center is only about 12mm beyond the edge,
less than the 22mm foot radius, and the actual calf intersects
the box top. The predicted frame satisfies a 32mm planned edge
erosion but the actual leg does not. Prediction is one-stage-ahead;
a stop can be inside that stage, so the exact-stop difference
includes timing and tracking, not a same-timestamp prediction score.
The regularly sampled end-of-stage planar prediction vs actual
foot-center errors (only validation/test) are p95 52.0mm blind,
40.6mm/40.7mm oracle, likewise aggregate diagnostic, not a
full-body contact model.

This supports a **whole-leg geometric clearance / contact timing**
blocker, rather than lack of terrain height alone or solver flag
failures. It does not prove exactly which motor/model mismatch
causes the tracking lag. The main project controller must not be
promoted. Do not run the higher strips or complete course.

## Next discriminating experiment

Freeze current negative baselines. Capture complete actual
pre-descending FL/RL integration states on independent normal-start
replays; at an actual near-edge state test candidate landing and
whole-leg IK feasibility in separate cloned MuJoCo model.
Use true collision-geom distances (e.g. MuJoCo geomDistance /
transformed lower-leg capsule with the actual strip), not simply
toe-center margin. Measure reachability, full shank clearance
through the **entire lowering path**, physical support and
joint/torque-envelope compatibility. Determine whether any safe
ground-side touchdown exists at the actual predicted reachable base
pose; if not, distinguish timing/layout feasibility from low-level
tracking. Then test geometry-conditioned planned descent region
with a physically observed admission (including shank clearance,
not just planned foot target), preserving safe stance of other legs
and the original local time/physical guard, never teleporting or
raising the body artificially. If no independently verified safe
effect exists, retain the failed route without promotion. Moving
farther before hitting harder is not improvement.

## Reproduction

Same pinned external v0.3 source and Python environment as v126.
Use existing pinned asset fetch. The independent diagnostic
arms were fixed at the end of design, with additional read-only
exact contact/next-stage prediction instrumentation. Current code
can also log those receipts in design rerun.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmark.fetch_assets --cache .asset_cache
python -m training_public.terrain_ssqp_strip_v127 --upstream ../ssqp_upstream --cache .asset_cache --split design --out /tmp/strip_v129 --workers 6
for split in validation test; do
  python -m training_public.terrain_ssqp_strip_v127 --upstream ../ssqp_upstream --cache .asset_cache --split "$split" --candidate diagnostic_all --out /tmp/strip_v129 --workers 6
done
python -m training_public.terrain_ssqp_strip_audit_v129 --path evidence/terrain_ssqp_strip_v129
python -m unittest discover -s tests -p test_terrain_ssqp_strip_v129.py -v
```

Archive contains actual native contact data, planned foot references,
solver status, exact matching state/geometry/command hashes, and
physical stop receipt (independent splits). Hosted tests replay
archive checks; actual native solver/physics experiments were run
locally.
