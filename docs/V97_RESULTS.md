# v97 — isolate actuator-gain degradation from reference decisions

Simulation only; independent adaptation study inspired by Yumu Wang,
[Adapting Strong Receding-Horizon Quadruped Stair Policies](https://arxiv.org/abs/2612.40820),
December 2026. The paper's own stair policies and reported outcomes are not
reproduced. In contrast to v42, this hook operates inside the native PD
actuation step, after the frozen policy and kinematic joint range clipping,
and does not change the reference action history. All original torque,
velocity, contact, body-envelope and numerical checks remain in place.

Only proportional gain is scaled to 1.00, 0.85, or 0.70. Damping is unchanged.
A known-gain diagnostic can add a target-direction correction bounded by
0.10 rad, and respects existing joint range and torque limits. This deliberately
has access to the simulator's gain label; it is not a deployable estimator.
The causal measured-lead arm instead uses previous nominal target minus
measured joint angle with sign-consistency, loaded-foot, margin, attitude,
slip and non-foot load conditions. Its computation never receives the
perturbation label. No neural training, novel weights or hardware controller
is claimed. The hook is optional and disabled in ordinary existing entry points.

Stage v97 runs 48 native attempts, 196,724 actual 2 ms substeps, on four fresh
normal-start seeds per condition (both scene family parities), two simple scene
variants (flat and original strips without tall boxes), three gain scales and
frozen versus oracle arms. The simple controller's predeclared 3.25 m,
15-control stopped capture and 480-control budget must all pass. Even nominal
flat runs time out with 3.006–3.075 m final X, so the simple scene is a
tracking/progress diagnostic, not a qualified success benchmark. The
0.70 gain flat frozen arm falls 4/4; the capped known-gain arm falls 1/4,
but completes no strict capture. Do not equate survival with successful motion.

See [exact receipts](../evidence/actuation_v97/v97_summary.json) for all
conditions and stage v98 for the locked measured-lead comparison. The same
plant perturbation, limits, seed and initial geometry are shared by each arm.
