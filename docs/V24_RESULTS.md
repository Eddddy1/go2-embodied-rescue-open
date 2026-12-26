# v0.24: contact-aware native world-model screening and route check

**MimicNow-inspired research direction, not a reproduction of its results.**
Reference: [arXiv:2612.39768](https://arxiv.org/abs/2612.39768).
This module learns short-horizon action-conditioned physical-transition and
risk predictions, then ranks measured native action windows offline. It
does **not** optimize a control policy with BPTT, roll out unknown future
policy actions, intervene online, or substitute a learned world model for
MuJoCo. Native physics alone establishes route success. The separate v22
projected-sequence live adapter remains an unqualified candidate.

## 1. Data collection and actual learning

The native recorder wraps unchanged v21 course motor and records its
absolute commanded joint position target at each control update, current
and actual next physical state, elapsed native substeps, command and
observed risk code (tall contact, body clearance exit, fall). A terminal
partial control is retained. State continuity and total physical-substep
counts are checked for every archive. No fabricated padding states enter
the training target. Both frozen baseline and v18 integrated arm run
the same normal-start seeds in the full original scene and goal course:
first obstacle, second obstacle, then final goal [3.6,0] within .18m
and stable stop. Final inward return is authorized only after actual
body rear clears second obstacle plus .02m.

Five physical domains: nominal; low friction multiplier .62–.78; mass
and inertia scale 1.10–1.20; third-strip height scale 1.10–1.22; combined
(all three). Perturbations use seed-randomized known factors before live
execution, not training domain labels masquerading as measured feedback.
Every domain contains both fixed and irregular original terrain families.
Fresh seed splits per domain:
- train 24000/24020/24040/24060/24080 starts, four consecutive each;
- validation 24200/24220/24240/24260/24280 starts, two consecutive each;
- test 24400/24420/24440/24460/24480 starts, four consecutive each.

| Split | Native courses (2 arms) | Native physical substeps |
|---|---:|---:|
| Train | 40 | 205,867 |
| Validation | 20 | 118,410 |
| Test | 40 | 197,955 |
| Total | 100 | 522,232 |

Native numeric eligibility is retained, not silently dropped: 98/100 eligible.
Both train arms on seed 24083 (combined) recorded FIRST_GAP_TIMEOUT with
peak total normal force 755,160.77N; numeric-invalid receipts are archived
and excluded from fitting. Validation/test all numerically eligible; peak
total normal force 1605.91N / 2324.75N respectively in these cohorts.
A numeric-invalid native episode is never counted as a successful route.
No physical-robot safety inference is warranted.

### Representation and training

- 63D measured state: qpos19, qvel18, conservative body AABB x/y bounds4,
  upright1, per-foot measured load/slip/nonfoot load/clearance/ahead rise
  (4×5), total nonfoot load1. Foot/leg load and total nonfoot force use
  log1p nonnegative N; no hidden teacher action labels. Exact layout
  condition includes 7 known parameters: friction, mass, strip-height
  multipliers, third-strip center xy and half-size xy.
- Known 12D absolute joint targets, not unknown future policy actions.
  Residual transition MLP 82→128→128→64, SiLU hidden, output next 63D
  normalized state and one risk logit. Normalize using train-only mean/std
  (std floor .02). AdamW lr .001, weight decay 1e-4, seed2401; 1,200
  gradient updates; 96 negative/32 positive training windows sampled with
  replacement. Loss mean four-control Smooth L1 state prediction plus
  .25 BCE on maximum risk logit, target actual risk in ensuing up to
  eight controls. Gradient norm clipped to1. This unrolls only the
  **world-model fitting graph**, not an actor optimization graph.
- 19,552 numeric-valid full native training controls; 19,438 overlapping
  four-control windows, 123 positive risk windows. Training loss
  .39172 (update1) → .04346 (update1200). Training loss does not establish
  native success or held-out prediction quality.

## 2. Locked world-model screening

Screening windows sampled every four controls from native episodes, up to
eight controls long, minimum four remaining. Actual risk label is any
physical tall contact, body clearance exit, or fall within the valid
window. Ranking baseline is initial geometry/tilt; world-only maximum
predicted risk probability; world+geometry adds .25 × max piecewise
AABB proximity penalty along model-predicted states (0.04m margins).
The latter is a learned-state geometry score, not an exact native mesh
distance or safe-motion certificate. For vectorized partial terminal
windows the action tensor repeats final input only beyond valid horizon;
those positions are masked from rankings, and state prediction error
uses real complete controls only.

The 30% highest-ranked windows are shortlisted in all three methods;
no optimization of a decision threshold on test. Numerically-invalid
courses excluded from model scoring, but remain route receipts.

| Split / ranking | Windows | Unsafe | Selected | Caught | Recall | Precision | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation current geometry | 2,955 | 17 | 887 | 13 | 76.47% | 1.47% | .8729 |
| Validation world only | 2,955 | 17 | 887 | 15 | 88.24% | 1.69% | .8980 |
| Validation world+geometry | 2,955 | 17 | 887 | 17 | 100% | 1.92% | .9781 |
| Test current geometry | 4,940 | 42 | 1,482 | 38 | 90.48% | 2.56% | .8844 |
| Test world only | 4,940 | 42 | 1,482 | 20 | 47.62% | 1.35% | .6228 |
| Test world+geometry | 4,940 | 42 | 1,482 | 40 | 95.24% | 2.70% | .9236 |

The combined score improves test unsafe-window recall by only **two
windows (38→40 of 42)** at the same shortlist budget. The world-only score
generalizes poorly (20/42, worse than initial geometry), and combined
precision is only 2.70% under rare event imbalance (40 of 1,482 selected).
Two positive test windows are missed even by combined screening.
Overlapping windows, shared course states and duplicated paired prefixes
are correlated: **not independent events or independent Bernoulli
trials**, not 42 separate failures, and not evidence of real-world
safety. No probability-calibration or generalizable risk-certification claim.

### State prediction comparison

| Split / horizon | Full-control evaluation windows | Learned xy MAE (m) | Persistence xy MAE (m) | Joint MAE (rad) |
|---|---:|---:|---:|---:|
| Val 1 control (20 ms) | 2,955 | .01047 | .00295 | .00754 |
| Val 4 (80 ms) | 2,951 | .02792 | .01180 | .02480 |
| Val 8 (160 ms) | 2,931 | .04398 | .02350 | .04176 |
| Test 1 | 4,940 | .01124 | .00308 | .00797 |
| Test 4 | 4,930 | .03047 | .01231 | .02638 |
| Test 8 | 4,890 | .04916 | .02447 | .04361 |

**Learned xy state prediction loses to even simple persistence at every
reported horizon.** Risk ranking with geometry may be a useful diagnostic
despite a weak dynamics model, not a validated long-horizon predictor or
a safe substitute for physical contact evaluation. Test horizon8 xy MAE
is about twice persistence. Full z/upright/force errors and counts are in
the summary JSON.

Timing only for the actual batched *known-action* model inference:
26.13ms validation and 40.29ms test. Native summed episode worker-wall
capture times 78.32s and 134.97s include actual course physics and capture;
these values are not a matched end-to-end policy-speed benchmark and
cannot be interpreted as autonomous rollout or deployment speedup.

## 3. Native paired course evaluation: v22 sequence adapter

A separate live native diagnostic plugs v22 projected support sequence
into the frozen v21 course, preserving original prefix, support/stall
trigger, standard safety guards, and exact same seed/domain setup.
Teacher attempts only after sustained slow positive-demand stall and
actual support eligibility near the raised strip. If projection rejects
all candidate legs, abstain. The adapter carries actual physics, uses
absolute joint targets and bounded hold between steps, never teleports.
It does **not** use the v24 offline risk screen as an online intervention.

Entries below: `goal successes / tall contacts / body exits / falls`.
All attempted courses remain denominators. Validation n=2 per domain,
test n=4 per domain; 10/20 attempts respectively per arm.

| Split / domain | Baseline | v18 | v22 sequence |
|---|---:|---:|---:|
| Validation nominal | 1/0/1/0 | 1/0/1/0 | 1/0/1/0 |
| Validation low friction | 0/0/1/0 | 0/0/0/0 | 0/0/1/0 |
| Validation mass high | 0/0/2/0 | 0/0/2/0 | 0/0/2/0 |
| Validation strip high | 0/0/2/0 | 0/0/2/0 | 0/0/2/0 |
| Validation combined | 0/0/1/0 | 0/0/1/0 | 0/0/2/0 |
| **Validation total** | **1/0/7/0** | **1/0/6/0** | **1/0/8/0** |
| Test nominal | 0/0/4/0 | 0/0/4/0 | 0/0/4/0 |
| Test low friction | 0/0/4/0 | 0/0/4/0 | 0/0/4/0 |
| Test mass high | 0/2/1/0 | 0/2/1/0 | 0/2/1/0 |
| Test strip high | 0/0/1/1 | 0/0/1/1 | 0/0/2/1 |
| Test combined | 0/0/3/0 | 0/0/3/0 | 0/0/4/0 |
| **Test total** | **0/2/13/1** | **0/2/13/1** | **0/2/15/1** |

Paired prefix and setup identity was checked with the actual v21 matched() contract: validation10/10 and test20/20 for each candidate versus baseline.

All arms first pass validation6/10 and test8/20; second pass
validation1/10 and test0/20; final goal validation1/10 and test0/20.
Same nominal validation success occurred with no new sequence controls
(frozen original behavior), not a v22 achievement. v22 validation triggered
2 cases: one all-leg landing-terrain rejection, one actual phase start
(48 controls) ending body exit, zero completed physical steps. Test
triggered 2 actual phase starts (81 total controls; strip-high and combined),
zero completed physical steps, both body exits. Numerical validity all
30 v22 receipts; 53,879 validation and 91,046 test native physical
substeps. v22 adds 1–2 body exits in each cohort and no gain in full goal
success. **No promotion**, narrow original support/clearance remains the
bottleneck, even though isolated v22 sequence had successes in less
constrained training domains.

The selected failure demonstration
`assets/terrain_world_screen_failure_v24.mp4` (.json sidecar)
is the exact actual test seed 24443 v18 receipt (SECOND_CONTACT, 5667
native substeps), with flagged known-action start control560, native
unsafe horizon7, score rank134 in top30%, 3.52s rendered excerpt. It
shows offline recognition of failure, not an avoided collision, rescue,
or improved route.

## 4. Reproduction, exact archive and checkpoint reload

```sh
# Native collection + train + locked screen. Use dedicated pinned asset cache.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training_public.terrain_world_screen_v24 --cache .asset_cache --out /tmp/world_screen_v24 --workers 3
# Native v22 course adapter on same locked domain/seed setup.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training_public.terrain_sequence_course_v24 --cache .asset_cache --out /tmp/sequence_course_v24 --workers 2
# Archive the original native arrays and receipts, no approximate compression.
python -m training_public.terrain_world_screen_pack_v24 pack /tmp/world_screen_v24 /tmp/world_screen_archive_v24
python -m training_public.terrain_world_screen_pack_v24 unpack evidence/world_screen_v24 /tmp/world_screen_restored_v24
# Evaluate supplied numeric checkpoint, without training or native simulation.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training_public.terrain_world_screen_v24 --out /tmp/world_screen_restored_v24 --evaluate-checkpoint models/terrain_world_screen_v24.npz
python -m unittest discover -s tests -p test_terrain_world_screen_v24.py
```

Archive `evidence/world_screen_v24/` contains 100 separate native episode
receipts, 60 unique exact NPZ transition byte archives (identical paired
files deduplicated), 12 XZ parts (<900,000 bytes each), compressed
native index, mapping with per-NPZ and compressed/raw part SHA256, summary
and screen-window labels/scores, and separate paired v22 route gzip receipts.
The unpacker reconstructs all 100 original NPZ files byte-for-byte,
checking every SHA; checkpoint SHA256
`a369915b9aafc57fd34dd5b2e81d1689f354b6705e4a1a790bcde518f5edee11`.
Re-unpack, re-pack (all 12 compressed parts, native compressed index, and archive mapping byte-identical), and checkpoint reload in this checkout verified exact published
validation/test rank metrics, prediction errors, native course statistics,
course counts and substep counts; model timing may vary and is excluded
from equality. Four unit tests pass (split parity/disjointness, label/rank,
model shape/finite gradients, geometric barrier). The archive is solely
native observed transitions; no generated virtual trajectories inserted
as observed evidence.

The v23 exact failed-state data and corrective learner remain separate,
and v24 does not claim training on those v23 snapshots. Future work needs
native safe support/recontact skill transfer, stronger held-out prediction
than persistence, independent risk-event evaluation, and a genuinely
closed-loop policy optimization and prospective safety intervention
study before claiming MimicNow-style policy acceleration.
