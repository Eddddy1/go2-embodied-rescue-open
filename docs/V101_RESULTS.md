# v101 — pre-contact pose projection and loaded-foot support ablation

Inspired by [Differentiable Stabilization Layer](https://arxiv.org/abs/2612.40524)
and [AWKN-Mark](https://arxiv.org/abs/2612.41209). These are independent
experiments; we neither reproduce the learned stabilization layer nor the
humanoid benchmark. Stage-level physical evidence and observed support
are the intended methodological transfer. Native MuJoCo with known map and
ideal body pose, not sensor-only physical robot deployment.

The frozen v32 prefix retains its original approach, reacquisition, strict
entry checks, physical contact/clearance stops and 220+380 control budgets.
Only a forward command in the 0.52m pre-face interval can be corrected:
project current lateral velocity and yaw rate over .18s to conservatively
expand the measured body envelope, then bound the lateral/yaw additions to
.075m/s and .15rad/s, retaining forward demand. This is a short-horizon
approximation, not a guaranteed viable set. No post-face inward bias (v36
already tested that family); no correction to approach, reverse, hold or
terminal commands. The support arm further requires 3 loaded feet, root
inside the loaded-foot-center hull by .008m, low measured foot slip, upright
and nonfoot force. Root projection is a heuristic, not a dynamic CoM/ZMP
certificate. Frozen action history and motor torque/speed bounds remain.

16 fresh development setups, four domains, 3 paired arms: 48 first-prefix
attempts, 189,967 native substeps, 45 numeric-valid. All three invalid are
matched same development layout. Valid first pass frozen 7/16, geometry-only
6/16, support-gated 7/16. Geometry-only changes 2 controls in one combined
route, losing a frozen first success. Support gating never changes a command
on development; its risk/validity/goal metrics tie the frozen arm. Development
selection selects the gated candidate among the alternatives; a no-op tie
is not evidence of improvement. Test it frozen on new layouts in v102 rather
than artificially widening the gate on locked data.

[Summary](../evidence/entry_v100/v101_summary.json) and [selection](../evidence/entry_v100/entry_selection.json).
