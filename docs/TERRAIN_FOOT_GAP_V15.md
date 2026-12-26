# v0.15 native low-level Cartesian foot residual

Simulation-only research candidate, first original tall obstacle after a
supported normal-start handoff. The frozen 235D terrain reference gait,
MuJoCo geometry and v14 upstream predictive entrance are unchanged.
Each evaluation seed is reset once at normal origin; the residual begins
only when the live v14 handoff criterion is satisfied. The same native
position, velocity, actuator state, policy history and elapsed time carry
through mode switch. Failed prefixes are included in all-attempt metrics
and excluded only from explicitly conditional handoff metrics.

The original high-level command selector updates every .2 seconds and
the learned actor outputs 12 bounded Cartesian foot displacements at 50Hz.
Each 3-vector is body-yaw aligned and mapped through the corresponding
local leg Jacobian with damped least squares (damping .055); limits
±[.035,.020,.055] m in foot space and ±[.10,.22,.25] rad per leg joint.
Loaded feet reduce residual to .3 (snag raises gate to at least .6).
The target is added to the frozen gait before the original joint range and
speed-dependent actuator envelope. Action smoothing .65 previous/.35 new.
No retraining or redistribution of external reference policy weights.

The 89D observation contains 45D native proprioception, corrected linear
velocity, world xy velocity, root height, yaw sine/cosine, lateral error,
current exact conservative body AABB y bounds, per-foot normal load,
tangential slip, leg non-foot load, clearance and ahead height change from
native downward rays, previous residual and longitudinal position.
Ideal simulator odometry/contact/geometry signals; no real sensor or safety
claim. Actual strict native 2ms substep guard is retained: conservative
transformed collision geom body AABB within ±.8m and tall-box force ≤1N.
Same original x≥1.89m and stable 15×50Hz updates with upright>.92,
yaw error<.20 rad, planar speed<.12m/s. Post-handoff timeout 320 control
steps and stall 250 updates, identical among frozen/heuristic/learned arms.

PPO uses 64×64 tanh MLP, 12 actions, 512 rollout steps/env, 128 batch,
4 epochs, lr=.00025, gamma=.995, GAE=.95, CPU seed 16015, 3 workers,
zero final mean-layer initialization, initial log std −1.5.
Train-only seed pool 16000–16029; failed prefix seeds are tracked.
Genuine supported handoff integration-state snapshots are cached on first
successful training prefix and restored after re-creating the same layout
only for repeated training episodes. These snapshots are not obtained
from evaluation and are never used to reset a physical route in evaluation.
This allows actual native PPO post-handoff transitions without repeatedly
paying for the frozen prefix. All evaluations regenerate each normal-start
prefix live with no restoration. Validation 16040–16047, test 16060–16071,
both disjoint. The learned candidate must improve completion versus BOTH
frozen gait and fixed swing-lift/lateral heuristic while avoiding per-family
success, fall, collision, or body-exit regressions on both splits.
No whole-route promotion even if first-gap candidate passes.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training_public.terrain_foot_gap_v15 --cache /path/to/dedicated/asset_cache --reference-cache /path/to/dedicated/asset_cache/rough_reference_v04 --output /tmp/foot_gap_v15 --workers 3 --steps 18432
PYTHONPATH=. python tests/test_terrain_foot_gap_v15.py
```

The cache is isolated from other simultaneous scene XML builders. The numeric
NPZ contains only self-trained residual MLP parameters; loader uses
`allow_pickle=False` and validates shapes and finiteness. Inference is
compared to SB3 deterministic policy at a native observation.

## Results (native and locked)

Exactly 18,432 post-handoff PPO transitions; 100 completed training episodes,
27 stochastic successes. 26 distinct genuine training handoffs were cached;
three training prefixes failed body clearance, one pool seed was unvisited.
No validation or test seed was used in training. Evaluation handoff
position/yaw and acceptance were exactly equal for each paired seed/arm.

| Split / arm | All attempts | Supported handoff | Completion | Body exits | Tall contact | Falls |
|---|---:|---:|---:|---:|---:|---:|
| Validation frozen | 8 | 8 | 3 | 3 | 2 | 0 |
| Validation heuristic | 8 | 8 | 0 | 7 | 1 | 0 |
| Validation learned | 8 | 8 | 3 | 3 | 2 | 0 |
| Test frozen | 12 | 11 | 2 | 8 | 1 | 0 |
| Test heuristic | 12 | 11 | 0 | 10 | 1 | 0 |
| Test learned | 12 | 11 | 2 | 8 | 2 | 0 |

The remaining test frozen failure is a stall; heuristic has one timeout.
The common failed prefix is counted in each arm's body-exit total.
Validation fixed/irregular completion frozen 3/4 and 0/4, learned 2/4
and 1/4; test fixed/irregular frozen 1/6 and 1/6, learned 2/6 and 0/6.
Conditional on supported test handoff, completion frozen=2/11, learned=2/11,
heuristic=0/11. Thus neither strict overall gain nor per-family risk gate
passes. **No promotion**.

Conditional test per-episode means (not frame-pooled):

| Mean | Frozen | Heuristic | Learned |
|---|---:|---:|---:|
| Foot clearance (m) | .01339 | .01518 | .01589 |
| Foot slip (m/s) | .05867 | .05218 | .05645 |
| Nonfoot load (N) | 1.896 | 226.613 | 3.492 |
| Abs applied joint correction (rad) | 0 | .01525 | .00333 |
| Absolute lateral error (m) | .05712 | .05915 | .05470 |

Learned residual produces a small real applied joint change and higher
clearance, but does not solve risk or irregular transfer. The heuristic
has very large nonfoot loads on this cohort, so clearance alone is not a
reliable success surrogate. These are descriptive measurements, not
causal attribution. Validation irregular seed16043 succeeded only with
learned residual: 8.30s/4150 native substeps from normal reset,
2550 post-handoff substeps, peak edge .76887m, no tall contact >1N.
The selected validation replay is a feasibility example, not held-out
test evidence or a complete route.

All raw training episode receipts, rollout mean rewards and paired 60
validation/test episode receipts (10Hz post-handoff traces) are archived in
`evidence/terrain_foot_gap_v15.json.gz`. External reference weights unchanged.
See model card and numeric residual checkpoint.
