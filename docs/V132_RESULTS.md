# v130–132: Whole-leg strip exit clearance and physical traversal

**First strict local traversal success, but narrow dynamic margin and
closed-loop clearance admission remain unqualified.** Parent
`55aec863ce271331ef587e7c490d6aa49fd9154b` (v129). Earlier 96 native
probes all stopped on nonfoot contact. Exact geometry/foot targets
moved the failure from the leading edge to the trailing-edge FL calf,
despite zero planned constraint residual. This batch separately tests
actual collision geometry/static reachability, the resulting frozen
exit target, and a fail-closed actual-state descent admission.

## Native fixture and unchanged gate

Keep the original model, original strip top .05m, x span .77–1.23,
all physical colliders, 2ms implicitfast, 23.5Nm /30rad/s torque-speed
envelope, 3SQP/100QP at 24ms, .48s horizon, start/stop stance,
measured-state reinitialize, 6.72s local command schedule (.6–6s
+.30m/s) and strict physical/solver gate from v129. Same actual
integration and geometry hash per paired group, no state assignments
after origin, no geometry changes or applied external wrenches.
Success requires full rear x>1.25m throughout last .24s, terminal
speed<.10 and angular<.40, upright>=.90 and >=50% steady response,
no nonfoot>=12N or numeric/fall/corridor violation, <=10% solver flags.
Local fixture omits other original strips and tall boxes for all
arms; no original whole-course or hardware result.

## v130: Real state replay, static whole-leg geometry

Eight independent normal-origin oracle_region attempts (13000–13003
across four domains × two poses, actual 16,524 native integration
steps). All reproduced trailing-edge nonfoot stop. Captured **102**
full integration snapshots at actual planning steps 160–172
(as reached), including qpos/qvel/ctrl, integration SHA, actual foot
centers, planned foot and next-stage qpos. Eight stage166 integration
states restored exactly into a separate MjData; no mutation of parent
or physics step during static scans.

At each pre-departure snapshot, evaluate candidates FL sphere-center
landing x 1.262/1.282/1.302/1.322/1.342/1.362m, actual y and
z=.022m (physical foot sphere; not the solver frame z=0).
13 samples of horizontal sweep above strip then vertical descent,
DLS IK only three actual FL leg joints, actual limits, all five
FL collidable geometry shapes versus true strip and ground. Compare
fixed observed base/other joints at stage166 versus moving base/other
joints interpolated from actual replay through stage172 (or last
captured stage); the latter is a **retrospective** feasibility oracle,
not a future state available to a live controller. No dynamics or
timed torque validation in these scans. Thresholds: all sampled
leg/foot-to-strip clearance >=5mm, nonfoot-ground clearance>=0,
IK center error<=3mm and estimated consecutive joint rate<=30rad/s.
This is a sampled kinematic condition, not continuous collision proof.

### Correcting the distance measurement contract

Initial native-only mj_geomDistance scans had nonmonotonic zero
readings on distant FL thigh cylinder vs box. The corrected scan
retains native raw query values, uses rigorous positive separation
of conservative *world AABBs* as a lower bound when disjoint, and
uses native signed estimate otherwise. In the corrected 1,248
path positions, 110 native zero readings have a positive AABB
separation, which must not be labeled actual intersection. Using
the conservative lower bound instead of a less conservative native
estimate also avoids false qualification. Preserve original raw
first scan summaries; recompute on the same actual snapshots, not
new physical trials. Both actual static scan passes total 2,496
path positions, 11,120 mj_forward calls, 24,960 native distance
queries. No integration steps in this count.

| Actual sphere-center target x | Fixed-root qualified (8) | Moving-root qualified (8) | Min strip clearance, fixed/moving (mm) |
|---|---:|---:|---:|
| 1.262 | 0 | 0 | .444/.466 |
| 1.282 | 0 | 0 | 2.136/1.221 |
| **1.302** | **8** | **8** | 8.195/5.308 |
| 1.322 | 8 | 8 | 11.522/11.522 |
| 1.342 | 0 | 8 | 11.522/11.522 (fixed IK error22.22mm) |
| 1.362 | 0 | 8 | 11.522/11.522 (fixed IK error41.62mm) |

Choose minimum common actual-clearance landing 1.302m. On the eight
native failure receipts the largest next-stage predicted minus actual
FL center x is .025923m (includes possible timing differences),
a diagnostic tracking allowance, not a same-instant causal effect.
Round 1.302+.025923 up to first tested moving-root-feasible target
**1.342m**. Important: this target is not feasible under the
frozen earlier root, so the physical native rollout must establish
whether base motion makes it attainable. This is a static-evidence
derived landing target, not arbitrarily changing a safety threshold.

## v131 design / v132 locked independent test

Three arms all use oracle_region v129 model and unchanged physical
plant/constraints. **old** original planned exit x1.262;
**clearance** clamp nominal ground-after-strip targets to x>=1.342
using the frozen selection, same phase timing and horizon;
**clearance_guard** identical candidate plus actual-state vertical
lowering admission at swing phase8/9, and actual floor load at next
stance boundary before allowing support switch. The admission
is deliberately fail-closed in offline simulation (stop trajectory,
not claim a safe hardware recovery); actual sampled current x/z
path in a cloned model must have >=5mm clearance. The guarded arm
never reaches the subsequent stance-support gate because it is
rejected on the first phase8 check. The unguarded arm has no new
geometry admission; physical risk guard stays in force.

Design eight matched groups (4 new seeds13100–13103 ×2 poses);
frozen geometry selection, test 16 matched groups (eight new seeds
13200/01,13210/11,13220/21,13230/31 ×2 poses).
Keep **all three** arms for independent testing; the guarded
failure is not silently discarded.

| Scope | Old | Clearance target | Clearance + actual admission |
|---|---:|---:|---:|
| Design strict success | 0/8 | **8/8** | 0/8 |
| Heldout strict success | 0/16 | **16/16** | 0/16 |
| Heldout stop due nonfoot contact | 16 | **0** | 0 |
| Heldout stop due geometry admission | 0 | 0 | 16 |
| Heldout actual whole rear and settled | 0 | **16** | 0 |

All numerical states valid. Independent clearance arm gains 16/16
strictly passing routes compared to zero baseline, no prior success
lost and no newly observed fall/nonfoot/solver exception. It passes
all four domains/two poses. Actual median last root x1.015→1.626m,
whole rear .64474→1.27540m (>1.25m final threshold), terminal peak
planar speed median .02775m/s. Peak nonfoot median116.71N→0.
Side-loaded foot repeated samples among sixteen clearance runs 0
(v129 baseline about 396 for equivalent cohort), actual top load
samples28,145, eroded-edge loaded top samples6,227.
Flags 98/4480=2.19% for clearance; <=10% per run. Peak loaded-foot
horizontal velocity proxy median **1.194→1.613m/s** (worse; unequal
completed progress, not a direct comparable slip rate). No safety
or robustness conclusion from narrow fixture success.

Actual strict geometry admission rejects every design and test at
stage168, before scheduled lowering. Heldout median fixed-current-x
vertical scan clearance .002308m (<5mm) although current sphere
center x~1.286 and z~.098. The two configurations have identical
preceding native controller. This suggests the static gate is
not yet aligned with dynamic horizontal sweep and load transfer;
it is not evidence the guard can be safely removed.

## Extra v132 actual native clearance trace

Four additional DEFAULT-pose domain seeds13280–13283, matched
old/clearance actual normal-origin replays, instrumentation only:
old0/4, clearance4/4 strict. Sample every 2ms in actual stage166–176
as reached, measure all five FL geom versus true strip.
294 actual old and 528 candidate position samples = 4,110 native
geometry queries on actual trajectory, reported separate from
static IK and dynamics.

| Domain | Old minimum FL nonfoot distance (mm) | Clearance minimum (mm) |
|---|---:|---:|
| nominal | −.478 | **1.301** |
| low friction | −.936 | **.936** |
| high mass | −.939 | **.794** |
| combined | −1.173 | **1.704** |

Old penetrated and contacted; all clearance runs no actual
nonfoot contact. But the new physical margin **.79–1.70mm is below
the 5mm kinematic reserve**. There is a physically meaningful
reason not to promote a live admission or harder terrain.
For typical candidate actual FL center x≈1.289 at stage168 and
z≈.098; by stage169 end x≈1.318,z≈.067; at stage170 the planner
switches to stance while actual foot still ≈.066m high. The
actual loaded/lowering foot then moves backward as it descends
to ground (stage171 end x≈1.274–1.278 and z=.003–.006).
Minimum calf margin appears during this phase, stage171.
The plan target1.342 and solver feasibility do not describe
the actual moving lower-leg envelope. The current fixed-x vertical
admission is conservative early, but actual margin later really
remains <5mm. Do not call its rejection a meaningless false positive.

## Native counts and next step

| Experiment | Actual attempts | Native 2ms steps |
|---|---:|---:|
| v130 capture | 8 | 16,524 |
| v131 design | 24 | 59,532 |
| v132 independent | 48 | 119,064 |
| Additional live geometry trace | 8 | 21,702 |
| **Total** | **88** | **216,822** |

All 88 numerical valid, zero learned gradient updates, zero complete
rescue courses or hardware. Static admission adds 24×7=168 actual
IK sample positions, 480 forward calls and 1,680 native distance
queries, no dynamics. Keep these distinct from 2,496 static scan
positions and 822 actual trace positions. Archive regression tests
check exact stored states, selection, physical outcomes and
small-margin limitation. Previous 383 and three new tests pass.

**Next:** evidence now supports moving beyond fixed toe margin to
*phase-confirmed dynamic support transition*. Keep the single strip,
same geometry, original budget and safety gate. Use actual later
contact/foot height + full-leg clearance, not scheduled foot-plane
label alone, as admission to transferring support to the new pair.
Test a bounded extra support overlap / stance-confirmation dwell
while the previous support pair remains active and the descending
foot reaches actual ground load; planner body/leg trajectory stays
consistent during elapsed physical time. No resetting or extending
the allotted local attempt; no search on the heldout seeds. Compare
original ungated1.342 and deliberately safe rejection baseline,
record any solver/physical failures; predeclare >5mm measured
whole-leg clearance improvement as additional robustness diagnostic
without relaxing physical terminal gate. If same-step physical
clearance cannot be reliably achieved, stop the simulated attempt
and record failure rather than switch support blind or suppress
collision. Success of the unguarded single-strip candidate is real
offline evidence, but **not** adequate for more complex strips/whole
course until dynamic clearance/support admission is qualified.

Official paper/code/terrain API remain as in v129; no copyrighted
third-party source/meshes redistributed. Real-robot claims in
[2612.38079](https://arxiv.org/abs/2612.38079) are authors', not ours.

## Reproduction

Pinned source v0.3 commit87cdbfa1991eeb8651b997b65ec46be87badccba,
Python3.12/numpy2.3.5/MuJoCo3.3.7/ssqp0.3. Original assets separately
fetched via existing benchmark code. Capture script now runs both
raw native-only and corrected static query variants on the same
snapshot; earlier run discovered the native zeros and re-evaluated
from preserved actual states.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmark.fetch_assets --cache .asset_cache
python -m training_public.terrain_leg_clearance_v130 --upstream ../ssqp_upstream --cache .asset_cache --out /tmp/leg_v132 --workers 4
for split in design test; do
  python -m training_public.terrain_leg_candidate_v131 --upstream ../ssqp_upstream --cache .asset_cache --out /tmp/leg_v132 --split "$split" --workers 6
done
python -m training_public.terrain_leg_actual_trace_v132 --upstream ../ssqp_upstream --cache .asset_cache --out /tmp/leg_v132 --workers 4
python -m training_public.terrain_leg_clearance_audit_v132 --path evidence/terrain_leg_clearance_v132
python -m unittest discover -s tests -p test_terrain_leg_clearance_v132.py -v
```

The archive contains full actual pre-contact integration states,
native traces, static scan search, guard admissions and true
geometry distances. Hosted tests replay stored receipts; physical
integration and SSQP solves actually ran locally.
