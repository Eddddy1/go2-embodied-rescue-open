# v0.9 experiment protocol (not a release)

This branch contains new simulation-only candidate experiments, not verified results. The v0.8 main branch and defaults stay unchanged.

1. Peak-constrained recovery: optimize six bounded parameters around the frozen v06 student during early recovery, using train-only native fall captures, 8 candidates x 2 search generations, disjoint seed groups. Compare direct PD, v06, v08 recenter and candidate on the same native integration states. Count terminal recovery and peak displacement <=0.65 m at 20 ms control samples separately. Gates require an overall peak success improvement and no direction or terrain subgroup regression versus both v06 and v08 recenter, on validation and test. Optimization is deterministic CEM, not PPO or new neural actor training. The sampled base-position constraint is not a continuous swept-body safety certificate.
2. Obstacle route: physical tall box colliders, same fixed/irregular families and recovery student; local reanchor vs known map vs ideal horizontal ray-hit occupancy using simulator odometry. 4 dev, 4 validation, 6 test seeds; all three arms run every seed. Hard stop on tall obstacle contact >1 N per native substep. The range arm sees only dedicated tall obstacle geometry, not a general real-world sensor. No simulator reset during recovery. No default promotion.

Reproduction after dependency install and hash-pinned asset fetch:

```bash
python -m training_public.terrain_peak_recovery_v09 --output training_runs/peak_v09 --population 8 --generations 2
python -m training_public.terrain_obstacle_route_v09 --reference-cache .asset_cache/rough_reference_v04 --output training_runs/terrain_obstacle_route_v09
```

The branch-only workflow runs each experiment with read-only repository permissions and uploads full generated receipts. No historical private assets or original third-party model tensors are included. Results require reviewing actual successful workflow execution; no hardware safety or rescue capability is claimed.
