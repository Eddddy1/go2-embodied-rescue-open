# v115–117: First headless SSQP Go2 MPC flat qualification

**External low-level alternative, simulation only.** No terrain-course
or hardware promotion. Parent: v114 geometry factorial
`2ad50433da4baaddb8b953195344974cadcef312`. Its raised-strip ablation
motivated changing the locomotion mechanism rather than retuning the
frozen reference's lateral commands. No model training occurred.

## v115: Reproducible external interface

We tested the official SSQP release v0.3, source revision
`87cdbfa1991eeb8651b997b65ec46be87badccba`, PyPI wheel ssqp==0.3
(CPython 3.12 Linux x86-64; AVX2/FMA present), numpy 2.3.5 and
MuJoCo 3.3.7. Sources:
[paper](https://arxiv.org/abs/2612.38079),
[repository](https://github.com/upatras-lar/ssqp/tree/87cdbfa1991eeb8651b997b65ec46be87badccba),
[official walking example](https://lar.upatras.gr/ssqp/examples/go2-walking-mpc/),
[package release](https://pypi.org/project/ssqp/0.3/).

The BSD-3-Clause repository includes a LICENSE and THIRD_PARTY_NOTICES.
The Go2 assets are externally obtained from that same revision; no
third-party source or meshes are redistributed here, and we have not
established independent provenance for each of the upstream meshes.
The public adapter checks SHA256 for the four reviewed code/XML files,
loads only the audited setup prefix, omits joystick/GUI, and uses the
official HPIPM reduced inverse dynamics, 20-stage 0.48 s horizon,
24 ms update and 2 ms physics. An optional residual-audit flag enables
additional logged fields without changing the solver/control logic.
The paper's results are the authors', not project results.

A static audit (zero dynamics steps) checked a non-symmetric pose and
velocity: quaternion/velocity transformation round trip 2.78e-17;
maximum Pinocchio / MuJoCo foot-frame discrepancy 1.14e-16 m; the
12-element computed torque permutation matched actual actuator-to-joint
IDs exactly. The upstream model and original repository-fetched Go2
have equal total mass 15.206408 kg, joint names/order and motor names,
gears and XML ranges, but actuator order differs (upstream FR/FL/RR/RL,
original FL/FR/RL/RR). This does not establish identical geometry,
contacts, dynamics or initial posture. Their XML hashes differ; our
old reference additionally caps effort at 23.5 Nm under a 30 rad/s
torque-speed envelope, while this initial upstream flat test uses
the XML limits 23.7 / 45.43 Nm. A fair policy comparison needs the same
simulation plant and original software cap. We deliberately do not claim
a policy gain from these separate fixtures.

## v116–117: Native test protocol and results

All eight upstream scene boxes were disabled below the floor before
integration. No changes to the physical geometry during rollout.
A fixed 3.6 s experiment (1800 2 ms steps) used zero demand initially;
from 0.6 s to 3.0 s applied the indicated velocity through the upstream
acceleration limit (world/body coordinate conversions retained); final
0.6 s demand is zero. No action on real hardware. Terminal
qualification, frozen before the nominal runs: no falls (height < .19 m
or upright < .55), no non-foot terrain normal load >=12 N, finite
physics with total force <=10000 N and zero warnings; mean steady axis
response >=50% of request for a motion test; upright >=.90 during the
1.3–2.9 s steady window; last .24 s speed strictly below .10 m/s and
angular speed below .40 rad/s; no solver exceptions, known
convergence flags on every solve and <=10% max-iteration failures
without loose success. Timing recorded separately (not a real-time
certification). No original course corridor/goal evaluated in this
flat fixture. All original course conditions must still hold in any
future course test.

| Phase | Scope | Native attempts | 2 ms steps | Qualified |
|---|---|---:|---:|---:|
| v115 | nominal static settle and separate forward residual logging replay | 2 | 3,600 | 1 |
| v116 | nominal forward, left, right, yaw | 4 | 7,200 | 3 |
| v117 | fresh seeds 11701–11704, 5 commands each | 20 | 36,000 | 16 |
| Total | flat local probes (not complete rescue courses) | 26 | 46,800 | 20 |

Four independent test groups, each with 12 small initial joint offsets
(±.005 rad, matched within group): nominal; friction x.65; base mass
and inertia x1.15; combined. These are diagnostic groups, one seed per
domain, not a population-level guarantee. No solver exceptions, falls,
non-foot contacts or numeric-invalid attempts in any run.

| Request | Test qualification | Measured steady velocity/rate across seeds |
|---|---:|---|
| zero | 4/4 | terminal planar peak .041–.049 m/s |
| forward +.30 m/s | **0/4** | +.3001–.3014 m/s |
| left +.12 m/s | 4/4 | +.1120–.1130 m/s |
| right −.12 m/s | 4/4 | −.1272–−.1267 m/s |
| yaw +.30 rad/s | 4/4 | +.3008–.3023 rad/s |

All four forward probes fail the unchanged terminal speed requirement
despite excellent steady tracking; peak final speed .1457–.1618 m/s.
Nominal replay reproduced the full sampled physical trajectory exactly,
with peak final speed .1451 m/s. The official gait continues alternating
even at zero command; residual momentum / continuing trot is a
hypothesis to test, not an exclusive cause established here.

3,900 actual solves: 140 max-iteration flags without loose success
(3.59%), 34 wall-time overruns >24 ms (0.87%). Pooled median/p95/p99
7.38/15.85/21.10 ms (cloud CPU, load varied; no deadline claim).
Peak applied torque 25.90 Nm, no XML clipping, peak joint speed
5.11 rad/s, no non-foot ground load. In the extra forward replay,
final trajectory constraint violation was zero according to solver
diagnostic (not a physical safety proof), median/p95/max stage gap
.01723/.02504/.17314, last derivative norms dx p95 .00142 and
du p95 7.07e-5. Keep the distinction between numerical solver
residuals and observed dynamic stability.

## Decision and next discriminating experiment

Do **not** run the original raised strip/tall-box course with this
unqualified controller, and do not promote a default policy. The
alternative demonstrates actual independent velocity authority, but
incomplete terminal capture and a mismatched torque-speed envelope.
Next compare the frozen controller and MPC on a common original
MuJoCo plant and identical 23.5 Nm / 30 rad/s actuator law with
joint-name mapping, identical initial conditions and command timing;
for MPC, compare continuous trot to a preplanned contact-handoff /
all-stance terminal state at a real gait boundary without extending
the original stop window or relaxing any safety threshold. First
qualify independent flat runs with the unchanged guard; only then
consider explicit exact strip geometry as a diagnostic oracle for
the original course, followed by sensor observations if warranted.
Avoid repeatedly tuning command thresholds if no credible terminal
and strip improvement. No actual casualty sensing or rescue
deployment was performed.

## Reproduction

Clone the upstream revision separately (no upstream files in this
repository), use Python 3.12 x86-64 with numpy==2.3.5,
mujoco==3.3.7 and the published ssqp==0.3 wheel. Fetch this repo's
existing pinned public assets if checking the original model contract.

```bash
git clone --branch v0.3 --depth 1 https://github.com/upatras-lar/ssqp.git ../ssqp_upstream
python -m pip install numpy==2.3.5 mujoco==3.3.7 ssqp==0.3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m training_public.terrain_ssqp_flat_v115 --upstream ../ssqp_upstream --name forward --out /tmp/ssqp_forward.json
python -m training_public.terrain_ssqp_flat_v115 --upstream ../ssqp_upstream --name forward --residual-audit --out /tmp/ssqp_residual.json
python -m training_public.terrain_ssqp_contract_v115 --upstream ../ssqp_upstream --original .asset_cache/go2/go2.xml --out /tmp/ssqp_contract.json
python -m training_public.terrain_ssqp_audit_v117 --path evidence/terrain_ssqp_v117
python -m unittest discover -s tests -p test_terrain_ssqp_v117.py -v
```

For the independent set use `--seed 11701 --friction 1 --mass 1`,
11702/.65/1, 11703/1/1.15, 11704/.65/1.15, with each of
settle, forward, left, right, yaw. Wall-clock timing nondeterministic;
archived traces, solver flags, and aggregate counts stored in
`evidence/terrain_ssqp_v117/`. The archive regression test does not
require the external SSQP binary, and therefore is not a live solve
on hosted CI. Native solves were actually executed locally.
