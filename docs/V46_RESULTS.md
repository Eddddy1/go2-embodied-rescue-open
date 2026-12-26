# v46: diagnose support-polygon feasibility before physical replant

Audited 20 actual intervention receipts from v40/v43–45, including seven
previous exact diagnostic replays, 4 development, 2 validation, and 7 test.
These are previously observed trajectories, not new independent experiments;
the earlier held-out sets are now historical diagnosis only. Exactly 10/20
start with an other-foot triangle smaller than 0.015 m² and 11/20 start
with only two loaded other feet. Only one of 20 records achieves six
ready controls, the prior local step on seed 40000. Area alone is not a
physical stability test; some wide triangles still have insufficient
load and nonfoot collisions.

The postprocessed native geometry is preserved in
`evidence/support_replant_v46/historical_geometry.json`. No additional
native substeps are claimed for this stage.

## Related work and scope

* [Learning the Cost Function for Foothold Selection in a Quadruped Robot](https://www.mdpi.com/1424-8220/19/6/1292)
  motivates local foothold scoring using terrain geometry and stability.
  Our bounded analytic proposal uses neither their learned score nor their robot.
* [A Differentiable Stabilization Layer for Blind Quadruped Stair Locomotion](https://arxiv.org/abs/2612.40524)
  motivates making contact and stability measurable before modification.
  We do not reproduce its prediction network, stabilizer, or single-stair results.
* [Adapting Strong Receding-Horizon Quadruped Stair Policies](https://arxiv.org/abs/2612.40820)
  motivates strict cross-domain controls and retaining negative results.
* [MimicNow](https://arxiv.org/abs/2612.39768) motivates collecting physically
  feasible reference trajectories from measured failure states; no imitation
  training is warranted without safe verified reference trajectories.

v47: select physically admissible proposals in normal-origin simulation;
v48: freeze the best new mode, test fresh routes. No claim of paper reproduction.
