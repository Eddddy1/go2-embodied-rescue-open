# v0.6 full-side recovery: frozen public comparator and independent native PPO failure

## Provenance and limits

Reference: [FR-Net companion Go2 recovery documentation](https://github.com/lu-yidan/FR-Net/blob/85c872d9bef0a74716d8d3fb1e89606c8a42101e/docs/go2_recovery.md), pinned source [configuration](https://github.com/lu-yidan/FR-Net/blob/85c872d9bef0a74716d8d3fb1e89606c8a42101e/legged_gym/envs/go2/go2_recovery/go2_recovery_config.py), [recovery environment](https://github.com/lu-yidan/FR-Net/blob/85c872d9bef0a74716d8d3fb1e89606c8a42101e/legged_gym/envs/go2/go2_recovery/go2_recovery_env.py), [root BSD-3-Clause license](https://github.com/lu-yidan/FR-Net/blob/85c872d9bef0a74716d8d3fb1e89606c8a42101e/LICENSE). It documents a **plain 45D proprioceptive PPO companion baseline**, not the published FR-Net mass-contact prediction model. No external code was imported or executed. The repository root license permits source and binary use with conditions; no checkpoint-specific license was found. **No external checkpoint or extracted actor tensors are bundled**. Obtain the pinned file on demand from the upstream Git blob: 59d35fd9d025f0c529de010c3c16ba61fdaff85a, 5,867,563 bytes, SHA256 e19fb55a201b99c104018763d1354bf1a52d6d4e11752a75118f360b71faf505. Direct raw URL returned 503; Git blob API retrieved exact verified bytes. Restricted torch.load(weights_only=True) succeeded without whitelisting any globals; actor-only tensors checked for shape, dtype and finite values and exported as local temporary numeric NPZ. No optimizer or critic is executed.

Adapter uses observed source contract: 45D ([angular velocity×.25, gravity, zero command, positions−curled, joint velocity×.05, previous clipped action]), ELU 45-512-256-128-12 actor, FL/FR/RL/RR hip/thigh/calf order inferred from pinned URDF and upright curriculum arrays; Isaac Gym runtime DOF ordering not independently recorded. Source PD30/.8, 20 ms cadence, action clip ±10 and .25 action scale around curved reference [0,1.5,-2.4]×4; native joint target/torque clamps remain Menagerie limits. The project baseline uses PD25/.5; source-PD direct comparator uses PD30/.8 with identical initialization, horizon and criterion. Neither transfer proves source simulator parity, actual robot behavior, mass-contact prediction, dynamic locomotion handoff, hardware safety, or novel recovery policy research. The external frozen policy is third-party, not user-trained.

## Independent protocol and outcomes

Same v0.5 native reset (folded pose settle .4 s, full 90° nominal side roll with perturbation, alternating flat and raised strip). Recovery horizon 220×20 ms=4.4 s; terminal 1 s stable upright (>0.94 orientation), height .24–.43 m above local nominal floor, speed <.18 m/s, angular speed <.4 rad/s, three feet in ground contact, bounded shift <.65 m. Validation seeds 60620–60625 and test 60630–60641 disjoint from all previous cohorts and training seeds. Side left/right each tested per seed, alternating flat/strip. Final stable criterion unchanged. These are repeated static simulated initialization trials, not field rescue or general fall recovery.

| Arm | Validation | Test | Left/right | Flat/strip |
|---|---:|---:|---:|---:|
| Direct stand v0.5 controls | 0/12 | 0/24 | 0/12 each | 0/12 each |
| v0.5 PPO frozen | 0/12 | 0/24 | 0/12 each | 0/12 each |
| v0.6 independent native curriculum PPO | 0/12 | 0/24 | 0/12 each | 0/12 each |
| Same-source-PD direct stand | 0/12 | 0/24 | 0/12 each | 0/12 each |
| Frozen external plain PPO (transfer) | 12/12 | 24/24 | 12/12 each | 12/12 each |

The external test was run twice (both 24/24); same-source-PD direct test 0/24. Independent v0.6 native PPO had 32,768 interactions, 148 completed episodes and zero training successes. It starts from zero residual mean, progressively increases initial roll and adds orientation Gaussian and upright-gated curled-to-stand target shaping. Native 48D v0.5 environment/controller, two worker processes; **not** a faithful training reproduction of FR-Net. Its selected final checkpoint was replayed independently, with exact identical validation and test receipts. Retain negative result: PPO training budget and handling of full side pose remain inadequate; external transferred policy establishes that recovery is possible in this native simulator.

## Reproduction

```bash
python -m training_public.terrain_getup_curriculum_v06 --output training_runs/getup_v06
python -m training_public.terrain_getup_curriculum_v06 --output training_runs/getup_v06_replay --checkpoint models/terrain_getup_curriculum_v06.npz
python -m training_public.terrain_getup_frnet_fetch_v06 --output /tmp/frnet_model_2000.pt
python -m training_public.terrain_getup_frnet_transfer_v06 --checkpoint /tmp/frnet_model_2000.pt --temporary-npz /tmp/frnet_actor_v06.npz --output training_runs/frnet_transfer_v06.json
MUJOCO_GL=egl python -m training_public.terrain_getup_frnet_render_v06 --checkpoint /tmp/frnet_model_2000.pt --temporary-npz /tmp/frnet_render_actor.npz --output training_runs/frnet_seed60631.mp4
python -m unittest discover -s tests -p test_terrain_getup_v06.py
```

Source PD comparison and all rows: evidence/terrain_getup_frnet_transfer_v06.json. Own negative training/replay: evidence/terrain_getup_curriculum_v06*.json. Own checkpoint NPZ/loader is project Apache-2.0. Upstream numeric actor extraction is local only. Visual replay seed 60631 side_left strip (upright .000216→.986866; terminal stable 3.56s; shift .3873m). No external original tensors are released; derived video, if included, shows simulator state rather than weight bytes.
