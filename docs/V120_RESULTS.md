# v118–120: Common-plant contact-scheduled terminal capture

**Strong flat-motion diagnostic, not original-course promotion.**
Parent: experiment/v117-ssqp-flat-qualification
(`7359193a96d94b1ff2be6e398daf66f851cfca0f`).
In v117 the external SSQP Go2 tracked forward speed but failed all
four independent terminal settles. This batch asks if terminating
the alternating gait with an explicitly planned four-foot support
phase fixes that mechanism while the original frozen 235D reference
and both MPC arms use the *same actual physics plant*.

## Common contract (v118)

- Original repository-fetched Go2 XML and its original MuJoCo
  implicitfast 2 ms physics, one planar floor, friction .9/.01/.001,
  group 5 for the same actual height rays. No raised strips or tall
  boxes; no original route success assertion.
- All three controllers start with exact matched integration-state,
  geometry, friction, mass, and command hashes per group. Two poses
  at z=.34: the upstream nominal standing joints, and the original
  reference DEFAULT joints; small seeded joint offsets ±.005 rad.
  This is a common flat cold-start fixture, not the original
  competition-course randomized initial x/y/yaw.
- All three obey the original software torque/velocity envelope
  **23.5 Nm / 30 rad/s**, joint limits for the reference target,
  and actual XML motor bounds. Joint-to-actuator IDs checked; SSQP
  torque is remapped by actuator names to the original plant.
  All three have the same actual plant. The external SSQP internal
  prediction model is still the pinned official v0.3 Go2 model,
  not an assertion of complete prediction/plant equivalence.
- Fixed shared 24 ms command table: target starts .6 s, stops 3.0 s,
  ramp 1 m/s² (yaw 2 rad/s²), 3.6 s budget, same five v117 requests.
  Frozen reference samples the table every 20 ms; MPC every 24 ms.
  Original reference observations use actual 187 height rays,
  linear/rotational body velocities, the original type_FLFRRLRR
  ordering and preceding raw action. Frozen reference plays the
  requested command directly, without the original course's separate
  route planner, staged navigation or warm-up controller.
- Retain the v117 flat guard: height .19, upright .55, non-foot
  load 12 N, numeric/force 10000 N; steady 1.3–2.9 s upright ≥.90
  and velocity response ≥50%, final .24 s speed <.10 m/s and angular
  speed <.40 rad/s; for MPC ≤10% nonconverged solves (max_iter
  without loose success), no solver error. No threshold/budget relaxed.

There are three arms: frozen reference, official continuous-trot MPC
(same upstream setup from v117), terminal-contact MPC. The latter
anticipates the first complete gait boundary after the zero command,
stage 130 (3.12 s). In the horizon beyond this boundary, no further
leg swings are planned: each foot targets its last planned touchdown,
all four contact constraints active, base pose target at support
foot centroid and frozen heading. After stage 130, those targets are
held; actual native physics is neither reset nor constrained by
external body locks. Both MPC arms retain the identical solver and
2-iteration/100-QP-iteration parameters, horizon, cost weights and
software limits. This is a structural gait+base-reference change;
the two changes are coupled, hence it is not a single-cause ablation.

### Interface debugging is not experimental evidence

A six-run preliminary pilot had the reference linear/angular
observation ordering reversed. Its raw archive is retained as
`contract_debug_000.json.xz`, and explicitly excluded from all
method comparisons. Two reference runs terminated in contact under
that incorrect interface, and must not be used against the reference.
After correcting the order, the reference initial encoder is
checked against the frozen implementation; validation/test also
compare byte-equivalent outputs at native steps 400 and 1000
when reached. Confirmed the originally selected type_FLFRRLRR
mapping. Corrected smoke runs were restarted. The 6 debug runs
(8,464 actual native steps) are counted as work, not valid comparisons.

## v119 and v120: locked evaluation

| Phase | Matched groups (3 arms each) | Native attempts | 2 ms steps |
|---|---:|---:|---:|
| Interface debug, excluded | — | 6 | 8,464 |
| Corrected smoke, seed 0, 2 poses × settle/forward | 4 | 12 | 21,600 |
| Validation, 4 domain seeds 11900–11903 × 2 poses × forward | 8 | 24 | 43,012 |
| Independent test, 8 domain seeds × 2 poses × 5 commands | 80 | 240 | 431,652 |
| Total (all flat local probes) | 92 valid comparison groups | 282 | **504,728** |

All attempts numerically valid; 0 gradients, 0 full rescue courses, 0
real robot trials. Domains nominal, friction ×.65, base mass/inertia
×1.15, combined. Test seeds 12000/12001, 12010/12011, 12020/12021,
12030/12031. Repeated commands/poses within a seed are not independent
terrain layouts. Heldout 80 paired groups span eight independent
seeds; not broad deployment generalization.

Corrected smoke pass 2/4, 0/4, 4/4. Forward-only validation pass
1/8, 0/8, 6/8; terminal MPC physically stopped on 8/8 but two
runs exceeded the unchanged solver flag limit. No promotion;
we ran the frozen independent flat battery to characterize the
mechanism rather than discarding negative results.

### Independent test results

| Metric | Frozen reference | Continuous MPC | Terminal MPC |
|---|---:|---:|---:|
| Native complete (80 each) | 78 | 80 | 80 |
| Strict stop + tracking + solver qualification | 18 | 0 | **72** |
| Meets terminal speed/angular thresholds | 66 | 0 | **80** |
| New observed nonfoot contact stops | 2 | 0 | 0 |
| Falls / numeric invalids / solver exceptions | 0/0/0 | 0/0/0 | 0/0/0 |
| Median terminal peak planar speed (m/s) | .02278 | .08437 | **.00819** |
| Median terminal 4-loaded-foot sample fraction | 1.0 | .10 | **1.0** |
| Motion-axis response/request median (motion probes) | .1123 | .9955 | .9961 |
| Peak applied torque (Nm) | 23.5 | 23.5 | 23.5 |

Compared with continuous MPC, terminal plan gains 72/80 qualified
groups, loses zero, no new physical-risk events. Compared with
the frozen reference, 55 gained, 17 prior successes retained,
one old success lost (solver-flag gate), no new physical-risk
events. Reference's very weak tracking on this small-velocity
cold-start sequence does not establish general inferiority: this
is outside the entire course guidance/handoff and its stronger
forward-command regime.

| Command (16 paired groups each) | Reference | Continuous | Terminal | Continuous → terminal median peak final speed (m/s) |
|---|---:|---:|---:|---:|
| settle | 16 | 0 | 15 | .08615 → .01021 |
| forward | 2 | 0 | 15 | .16306 → .02121 |
| left | 0 | 0 | 11 | .09228 → .00540 |
| right | 0 | 0 | 16 | .07233 → .00791 |
| yaw | 0 | 0 | 15 | .06673 → .00739 |

Every terminal-plan group physically stopped, with actual four-foot
support on all sampled final .24 s trace points. Forward steady
ratio .99392→.99492; stopping substantially improves without
meaningful loss of steady velocity tracking. For the nominal MPC
initial pose, terminal plan 40/40 passes; original reference
default pose 32/40. Domain pass counts nominal20/20, low friction18/20,
high mass19/20, combined15/20.

The eight unqualified trials were **all** in reference default pose
and exceeded solver flag threshold with **16–17/150** nonconverged
solves (limit 15). Each physically settled. Across test, continuous
1103/12000 flags vs terminal 927/12000; p95 wall time 35.62 vs
35.82 ms; 1442 vs 1352 >24 ms. These wall times are from six parallel
workers with variable co-resident compute load; no hard-real-time
claim. Across terminal test, reference default pose has 520 flags,
MPC-nominal 407. Early first .6 s contributes 175 vs 45; reference
default repeatedly flags at stages 8/9/11 (40/40 each), including
all eight failed cohorts. This supports testing startup contact plan
and measured-state warm start independently, rather than extending
stop time or relaxing the solver gate. It is not proof of the cause.

## Decision and follow-up

Successful structural **flat terminal capture** on matched original
physics; not yet qualified for the original terrain-course. We
retain all physical/safety criteria and the 10% solver gate, and
do not silently promote the 72/80 despite 80/80 physical stop.
Next separate (a) actual initial-state MPC warm-start vs existing
nominal warm-start and (b) a planned initial four-contact phase
prior to the first gait boundary, keeping the identical command
schedule, horizon, terminal plan and motor/physical contract.
Measure early-stage convergence and actual support, use independent
seeds. If necessary compare fixed 2 vs 3 iteration budget with
matched serial timing; avoid interpreting parallel worker
wall-time as embedded performance. Only a qualified low-level
configuration should progress to known-geometry strip feasibility;
an oracle geometry foothold plan is not proof of sensed deployment.
Full original course and all original clearance/goal criteria
remain untested by this experiment.

## Reproduction

Use original pinned assets via existing fetch scripts and official
SSQP v0.3 tag commit
`87cdbfa1991eeb8651b997b65ec46be87badccba`,
[paper](https://arxiv.org/abs/2612.38079) and
[official walkthrough](https://lar.upatras.gr/ssqp/examples/go2-walking-mpc/).
External source and model assets are not vendored. Same Python and
dependency versions as [v117](V117_RESULTS.md).

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmark.fetch_assets --cache .asset_cache
python -c "from pathlib import Path; from training_public.rough_reference_v04 import fetch_reference; fetch_reference(Path('.asset_cache/rough_reference_v04'))"
for split in smoke validation test; do
  python -m training_public.terrain_ssqp_common_v118 \
    --upstream ../ssqp_upstream --cache .asset_cache \
    --reference .asset_cache/rough_reference_v04/unitree_go2_rough/exported/policy.onnx \
    --split "$split" --out /tmp/ssqp_common --workers 6
done
python -m training_public.terrain_ssqp_common_audit_v120 --path evidence/terrain_ssqp_common_v120
python -m unittest discover -s tests -p test_terrain_ssqp_common_v120.py -v
```

The archived wrong-interface pilot is separately labeled and not
reproduced by the corrected command. All valid paired comparisons
and solver/foot support traces are archived, together with the
raw debug pilot. Regression tests replay archive checks, not
live SSQP solves on hosted CI. Actual native solves completed locally.
