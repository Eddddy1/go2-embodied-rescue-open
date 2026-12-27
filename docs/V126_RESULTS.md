# v124–126: Fixed SQP iteration budget on the qualified contact plan

**Flat offline qualification passed; no hard-real-time certification,
no original terrain-course or hardware result.** Parent
`a7538eeb6285e7dc0189c7958a6b68a42fa7f234` (v123). v123's startup
and terminal-contact plan physically settled 80/80 independent
flat probes but 1/80 exceeded the unchanged 10% solver-flag gate.
Remaining flags mainly occurred during steady motion. Rather than
retuning the gait or changing a success threshold, we test the official
MPC two versus three SQP iteration budget on exactly the same
contact schedule and native plant.

## v124: Matched design and admission

Retain v123's original actual MuJoCo Go2 XML, shared integration state,
geometry, pose, command hash, original force limits (23.5 Nm at zero
speed/30 rad/s torque-speed envelope), common 2ms physics and 24ms
MPC update, 20-stage .48s horizon, HPIPM 100 QP iterations. Both arms
use actual measured initial-state optimizer warm start and planned
four-contact start to stage30, normal trot, four-contact terminal
at stage130. Same 3.6s nominal command table (.6s motion demand,
3.0s stop). The **only** optimization change is preset 2 versus 3
SQP iterations. No physical state reset after time zero, no direct
forces or modified terrain/kinematics.

Frozen gate: no fall, nonfoot terrain load >=12N, numeric/force
violation or solver exception; upright >=.90 and >=50% requested
axis tracking in steady window; last .24s planar speed <.10m/s and
angular speed <.40rad/s; known flags every solve, <=15/150 max-iter
without loose-success. Timing captured separately; offline sim
integration does not wait for wall-clock completion. Constraint
residuals are additional diagnostics, not a replacement physical gate.

Fresh 12400–12403 seeds, four nominal/low-friction/high-mass/combined
domains × two starts × forward and left =16 groups (32 real runs).
2/3 iterations both 16/16 qualify, zero risk increase or lost old
success. Actual max-iteration nonloose flags 164→50 /2400 solves,
and stage-gap p95 .04103→.02786, p99 .22132→.05085. Such clear
reduction with retention meets the design admission (even without
an additional strict pass when both already 16/16), so we freeze 3
as the challenger for independent evaluation, with no other changes.

## v125 and v126 independent evaluations

Validation 12500–12503 (4 seeds ×2 starts ×5 commands =40 pairs),
test 12600/12601, 12610/12611, 12620/12621, 12630/12631 (8 seeds ×2
starts ×5 commands =80 pairs). Commands and starts within a seed
are not independent terrain samples. No repeat of the v123 failing
seed in this eligibility set.

| Split | Actual matched native runs | Native 2ms steps | Two strict | Three strict |
|---|---:|---:|---:|---:|
| v124 design | 32 | 57,600 | 16/16 | 16/16 |
| v125 validation | 80 | 144,000 | 40/40 | 40/40 |
| v126 independent test | 160 | 288,000 | **80/80** | **80/80** |
| Additional serial profiling | 8 | 14,400 | see profiling below | see profiling below |
| Total | **280** | **504,000** | | |

All attempts physically complete and numerically valid; no gradient
updates, no full courses, no nonfoot contact/fall/solver exception
in either arm. Three iterations retain all old strict successes,
no newly qualified groups in these new seeds (already 80/80 with two),
and no added observed risk. The v123 79/80 was a **different heldout
set**, not evidence of direct 79→80 success on identical scenes.

### Independent test detail

| Metric (80 runs/12,000 solves each) | Two | Three |
|---|---:|---:|
| Strict qualification | 80/80 | 80/80 |
| All physically settled | 80/80 | 80/80 |
| Old strict retained, newly gained, lost | — | 80, 0, 0 |
| Max-iteration nonloose flags | 745 | **186** |
| Actual iteration counts 1 / 2 / 3 | 3326 / 8674 / 0 | 3290 / 8014 / 696 |
| Solver stage gap median | .003315 | .002752 |
| Solver stage gap p95 | .037799 | .027434 |
| Solver stage gap p99 | .191602 | .042515 |
| Solver stage gap max | 1.87297 | .76512 |
| Last derivative norm dx p95 | .001006 | .000905 |
| Last derivative norm du p95 | 3.64e-5 | 3.67e-5 |
| Median axis response/request | 1.000302 | 1.000142 |
| Median terminal peak speed (m/s) | .008482 | .008771 |
| Any explicit solver time-limit flags | 0 | 0 |

The solver generally converges earlier and the 3rd iteration is
actually used in 696/12000 (5.8%) solves; 75.0% reduction in counted
nonloose flags, 27.4% lower p95 stage gap and 77.8% lower p99.
There is no physical tracking or settle gain to claim over the
already-successful new two-iteration cohorts.

### Preserve the tail counterexample

A smaller flag count / better typical residual **does not imply
uniform constraint quality**. Validation constraint violation
p99 is zero in both, but aggregate solver constraint violation
maximum .01140→1.97140; three-iteration validation combined yaw,
seed12503, MPC-nominal, native step576, max-iter nonloose and
stage gap .67465. Test constraint violation maximum
.003678→.068753 (combined yaw seed12631 at step696). Only 2
positive residual solves each arm on test (numerical threshold
1e-10), but three has one >.01, two none. Both affected trials
actually complete and meet the frozen aggregate flags/physical
guard. The solver diagnostic aggregates unlike constraint units;
we do **not** reinterpret 1.9714 as a literal physical distance,
a collision or a safety certificate. Retain the tail, log each
planned foothold/actual contact when experimenting with terrain,
and never trust flag count alone. The forward strip probe is a
conditional offline diagnostic, not a promotion for general yaw or
hardware. A candidate on actual terrain is only accepted with its
own strict physical and solver gate.

### Timing and scope

Six-worker concurrent test solve p95 two67.78 / three73.00 ms,
>24ms4031/4447 of 12000. Host scheduling and simultaneous
regression tests make these unsuitable for embedded latency
inference. Actual isolated-worker timing is recorded separately
below. The separate serial subset uses new nominal/combined seeds
12580/12581, DEFAULT pose, forward/left, 4 pairs. Both 4/4 qualify.
Flags 36→9/600; median wall14.34→14.68ms, p95 27.89→26.67ms,
p99 43.22→38.07ms, >24ms 50→55/600 (8.3%→9.2%).
Stage-gap p95 .04057→.02560, p99 .19016→.04646. 35/600
third-iteration solves. Both clock tails exceed the planning period;
small serial sample, no other project replay active but host scheduler
uncontrolled; this is not evidence of better hard-deadline
performance. No time limit was injected into the solver; 24ms remains
the simulated update interval, not a guarantee that computation
would finish before the real physical deadline.

## Terrain API static verification (0 native steps/0 solves)

Pinned external v0.3 source and official docs:
[terrain API](https://lar.upatras.gr/ssqp/concepts/terrain/),
[MPC API](https://lar.upatras.gr/ssqp/concepts/mpc/),
[paper](https://arxiv.org/abs/2612.38079),
[official code](https://github.com/upatras-lar/ssqp/tree/87cdbfa1991eeb8651b997b65ec46be87badccba).
The actual installed wheel accepted four FlatTerrain queries at
0/.05/.09/.13 m exactly, unit up-normal/tangent frame; a per-contact
`ContactConstraint.set_terrain(plane)` followed by restore
`None` on a finalized upstream setup; and constructing/updating
an **unattached** `FrameTranslationBound`. This is API acceptance,
not proof of a solved terrain-constrained contact. Archived
source hashes/queries in terrain_api_contract.json. Source indicates
a contact-specific plane changes height/friction frame; translation
bounds can be constructed before model finalization and activated
for the relevant frame/stage. A flat patch plane extends indefinitely,
so it is incorrect to use an elevated plane without a local
safe landing-region check/constraint. Bicubic heightmap interpolates
height with continuous slopes, which can invent a ramp over a
vertical edge; do not assume it accurately represents a box collider.

Original repo rubble strips are native boxes at x 1.0/1.5/2.0/2.5,
halfwidth .23/.22/.22/.22, top .05/.09/.13/.07m (nominal).
For the next **local oracle** feasibility stage, use same original
plane+single actual box, no terrain edits during integration and
independent matched flat-ignorant/geometry-aware foothold targets;
known exact top, eroded x/y touchdown region, explicit swing
clearance over vertical risers and actual contact/physics/foot
placement. Local traversal has distinct scope and must keep a
predeclared shared budget, original physical stopping rules,
full body corridor and actual rear clearance; no eased geometry for
the candidate. No full two-box/course assertion. Then consider the
other strips and original known geometry only if the first one is
qualified. The known geometry is an oracle, not a sensor result.

## Easy reproduction

Same dependencies/source/cache as v123; external assets remain in
their separate upstream repository, not copied to this repo.
Official v0.3 release commit 87cdbfa1991eeb8651b997b65ec46be87badccba.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for split in design validation test; do
  python -m training_public.terrain_ssqp_iteration_v124 --upstream ../ssqp_upstream --cache .asset_cache --reference .asset_cache/rough_reference_v04/unitree_go2_rough/exported/policy.onnx --split "$split" --out /tmp/v126 --workers 6
done
python -m training_public.terrain_ssqp_iteration_v124 --upstream ../ssqp_upstream --cache .asset_cache --reference .asset_cache/rough_reference_v04/unitree_go2_rough/exported/policy.onnx --split timing --out /tmp/v126 --workers 1
python -m training_public.terrain_ssqp_terrain_api_v126 --upstream ../ssqp_upstream --out /tmp/v126/terrain_api_contract.json
python -m training_public.terrain_ssqp_iteration_v124 --audit --out /tmp/v126
python -m unittest discover -s tests -p test_terrain_ssqp_iteration_v126.py -v
```

Archive checks reproduce counts, comparisons, native physical contract,
actual solver iterations and constraint tail. They do not rerun the
external solver in hosted CI. Actual native simulations were executed
locally.
