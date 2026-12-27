# v112–114: Factorial geometry diagnosis of the frozen Go2 course

**Diagnostic fixture ablation, not a controller improvement.** Parent:
experiment/v111-response-horizon, 515805b741d4f8f1254e53d257577fb1bda57dc6.
Previously, 400 ms lateral correction was measurable but insufficient
relative to natural drift. Rather than tuning lateral commands again,
we separate the raised terrain strips and tall obstacle box families
in the original course and ask which drives the frozen control failures.

## v112: Four matched physical fixtures

Each fresh domain/seed is run in four randomized-layout-matched
conditions (order is deterministic; seed is the experimental unit):

1. original: both tall boxes and raised strips,
2. strips only: both tall boxes moved below the floor,
3. boxes only: all raised strips moved below the floor,
4. flat: both families moved below the floor.

No geometry changes once the first native control starts. All copies
use the original reset, controller, reference, body corridor, stage
and goal predicates, original budgets and physical stop checks. For
removed geometry, only its vertical coordinate changes at reset; sizes,
rotations, retained geometry, full initial integration state and
original action history remain the same. The true modified scene is
seen by the existing reference height scanner. This tests the **combined
controller/sensing/dynamics** effect of each family in this simulator,
not a single contact mechanism or robot safety certification.

| Stage | Independent matched seed groups | Native runs | 2 ms dynamics steps | Numeric valid |
|---|---:|---:|---:|---:|
| v112 first-prefix design | 8 | 32 | 129,134 | 32 |
| v113 complete-course validation | 12 | 48 | 306,468 | 48 |
| v114 independent complete-course test | 16 | 64 | 392,270 | 64 |
| Total | **36** | **144** | **827,872** | **144** |

Of 112 complete-course attempts, 28 have original geometry and 84 are
diagnostic modifications; 32 first-prefix runs (8 original, 24 modified).
Zero learned-model updates, short branches or new physical robot trials.

We archive the exact initial-state hash; original and changed positions,
sizes, rotations and observed height rays; all original stage traces,
collision/clearance stops, first and second phase measurements, foot load,
slip and non-foot load. Every matched seed has identical normal-origin
integration state across all four arms. The exact original route remains
equal to its prior v37 wrapper under same-runner parity.

## v113–114: Independent factorial results

| Stage / condition | Original | Strips only | Boxes only | Flat |
|---|---:|---:|---:|---:|
| design first prefix (8 each) | 4 | 4 | 8 | 8 |
| validation first stage (12 each) | 7 | 7 | 12 | 12 |
| validation whole course (12 each) | 0 | 0 | 9 | 9 |
| test first stage (16 each) | 6 | 6 | 15 | 15 |
| test whole course (16 each) | 2 | 2 | 13 | 13 |

Test domain results:

| Domain (4 paired seeds) | First: original/strips/boxes/flat | Goal: original/strips/boxes/flat |
|---|---|---|
| nominal | 2/2/4/4 | 2/2/4/4 |
| low friction | 3/3/4/4 | 0/0/4/4 |
| high mass | 0/0/3/3 | 0/0/2/2 |
| combined | 1/1/4/4 | 0/0/3/3 |

At fixed original tall boxes, removing strips rescues 9/16 first-stage
failures and 11/16 full-course failures, loses zero prior successes:
+56.25 and +68.75 percentage points, respectively. The same paired
endpoint recovery occurs when no tall boxes are present. Removing
boxes while strips remain changes zero final success outcomes in the
held-out cohort; removing boxes without strips also changes zero
endpoint outcomes. Binary endpoint interaction (P11 − P10 − P01 + P00)
is zero in these samples, not proof of zero interaction in all courses.
Stratified seed bootstrap for the strip-removal risk difference at fixed
boxes, 2,000 resamples: first [31.25,75.0] pp, full goal [50.0,87.5] pp.
Small 16-layout test; within-domain seed bootstrap is descriptive and
does not certify generalization to new terrain populations.

Additional stronger evidence: all 16 test first prefix trace hashes
are **identical** between original and strips-only, and all 16
between boxes-only and flat, even though the tall boxes are physically
retained/removed. Validation has 11/12 identical original/strips-only
first traces and 12/12 boxes-only/flat. One original validation first
contact becomes a body-clearance exit when boxes are removed, so box
removal is not universally irrelevant to physical failure events.
The success gains are fixture-ablation results, not actual-course gains.

### Failure mechanisms and retained risks

Held-out 15 contributing overlap scenes per condition:

| Scene-mean observation while overlapping the original first box x-range | Original | Strips only | Boxes only | Flat |
|---|---:|---:|---:|---:|
| Mean absolute lateral root velocity | 0.141 m/s | 0.141 | 0.049 | 0.049 |
| Mean of peak non-foot normal load | 200.14 N | 200.14 | 0 | 0 |
| Mean max foot slip | 0.222 m/s | 0.222 | 0.149 | 0.149 |
| Mean minimum outer lateral margin | 34.03 mm | 34.03 | 134.77 | 134.77 |
| First-stage failure count | 10 | 10 | 1 | 1 |
| Full route outcomes: exits / contacts / falls | 12/0/0 | 12/0/0 | 1/0/2 | 1/0/2 |

Of 10 original first-stage failures, nine have actual final body envelope
overlap in x with the original tall box and a retained terrain strip;
one occurs before the original box. Merely x-overlapping a strip does
not establish a contact; the separately sampled loads are actual. High
non-foot loading and smaller margins with raised strips are descriptive
support for terrain interaction, not proof that slip alone causes failure.
Even removing both geometry families does **not** eliminate controller
failure: one first clearance exit and two later goal falls remain.
Changing the fixture removes the dominant observed obstacle burden, but
the full course remains unreliable on the unchanged fixture and not
safe on flat.

## v114: Height-scan visibility audit

Reset-only extra diagnostic across 32 independent fixtures (8 fresh
domain/seed sets × 4 arms), no native dynamics. Direct reference-mask
versus all-geom-group center ray pairs: 128 explicit rays, 64 tall-box
center observations. Original tall boxes use geom group **0** whereas the
reference ground height rays use mask [0,0,0,0,0,1], selecting group 5 only.

| Box at original center | Reference mask hit | All-group hit |
|---|---:|---:|
| Present (32) | 0/32 | 32/32 |
| Disabled (32) | 0/32 | 0/32 |

This explains why removing boxes has often no reference-scan effect:
the frozen locomotion reference does not see these tall boxes in its
height channel; the high-level original corridor and collision guards
still know or react to them. Do not infer the whole system is blind or
the boxes are absent in physics. This is a verified sensor contract,
not a proposed change to widen the reference policy's input distribution.
The 128 box-center comparison rays and 2,112 explicit setup rays
(12 per fixture across 144 motion fixtures plus 32 reset-only fixtures)
are 2,240 additional static ray queries, separate from regular route scans.

## Decision

The primary controllability bottleneck in these cohorts is the
raised strips/robot-support interaction under current frozen gait and
its sensing/tracking policy, **not** the tall-box collision alone.
This corroborates the lack of useful lateral command authority shown
in v108 and v111. Stop that velocity-command tuning line. Next investigate
a different low-level controller with an explicit contact-aware model,
not by removing geometry in the final evaluation.

A practical alternative is [Terrain-Aware Whole-Body MPC](https://arxiv.org/abs/2612.38079)
and the BSD-3-Clause [SSQP](https://github.com/upatras-lar/ssqp)
[Go2 MuJoCo walkthrough](https://lar.upatras.gr/ssqp/examples/go2-walking-mpc/).
The authors' 108/120 simulated courses and 22/30 operator-commanded
15 cm pallet crosses are **their** results, not ours. Official PyPI
[ssqp 0.3](https://pypi.org/project/ssqp/0.3/) has a CPython 3.12 x86_64
wheel. Start a bounded flat contact-aware MPC qualification, explicitly
verify velocity response/solve time/dynamics/actuator limits, then
retain original course geometry and safety checks in a known-geometry
diagnostic. Only if that arm works evaluate sensed terrain. No claim of
real-time controller feasibility, successful port or paper reproduction yet.

## Reproduction

```sh
python -m benchmark.fetch_assets
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m training_public.terrain_geometry_factorial_v112 --out training_runs/geometry_factorial_v112 --workers 6
python -m training_public.terrain_geometry_audit_v114 --out training_runs/geometry_factorial_v112
python -m training_public.terrain_geometry_observability_v114 --out training_runs/geometry_factorial_v112
python -m unittest discover -s tests -p test_terrain_geometry_factorial_v112.py -v
```

Raw receipts, fixture geometry, stratified bootstrap and visibility
diagnostic in `evidence/geometry_factorial_v112/`. No policy, weight,
controller threshold or default/main branch is promoted.
