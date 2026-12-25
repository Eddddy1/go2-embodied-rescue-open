# v0.4 direct low-level student distillation (negative result)

Two newly optimized 235-input, 12-output MLP checkpoints (192/128/64 ELU) trained from random initialization using numeric actions from the pinned Apache-2.0 external [reference](ROUGH_REFERENCE_V04_MODEL_CARD.md). All terrain observations and target labels are gathered by executing the reference in the native MuJoCo course. No original teacher tensors copied into these two student weights; they are teacher-supervised derivative research artifacts, source attribution in [NOTICE](../NOTICE). Student runtime performs direct network inference and the source-adapted joint mapping and torque contract, not a frozen actor plus speed/residual policy. External weight session is loaded by the common environment but never called in student-only evaluation. This is not an independently self-invented training objective or hardware controller.

24 native teacher train episodes, 7,542 labelled timesteps (13 success, 6 fall, 5 corridor exits), 6 distinct validation episodes, 1,864 timesteps (3 success). 2,000 AdamW BC updates with small proprioceptive/scan/history perturbations. Mixed-policy aggregation: 12 fresh episodes, 3,549 labelled timesteps (1,993 teacher actions, 1,556 student actions; 5 reached goal), 1,000 fine-tune updates. Failed trajectories preserved; they are imperfect teacher supervision and may contribute to failures.

BC validation MAE 1.76993 at first update→0.11442 raw action (0.0286 rad when scaled by .25). Mixed correction best offline MAE 0.10705 (at update901). Validation is teacher-state offline imitation, not closed-loop success; test checkpoint selection only offline. On 18 entirely fresh fixed/perturbed/irregular cases under the shared course-follower protocol:

| Actor | Success | Falls | Exit | Stall |
|---|---:|---:|---:|---:|
| Frozen original | 8/18 | 6 | 0 | 4 |
| 235D external teacher | 9/18 | 4 | 3 | 2 |
| New direct BC | 0/18 | 18 | 0 | 0 |
| New direct correction | 0/18 | 16 | 1 | 1 |

Despite low offline action error, student errors accumulate in the contact-sensitive gait loop. DAgger-style correction did not solve the issue. Do not use either student for deployment or as default. The separate full-actor PPO transfer experiment avoids converting the policy architecture and verifies initialization action parity.

## Reproduce

```bash
python -m pip install -r requirements-residual.txt
python -m benchmark.fetch_assets
python -m training_public.terrain_distill_v04 collect --output training_runs/terrain_distill_v04
python -m training_public.terrain_distill_v04 train --output training_runs/terrain_distill_v04
python -m training_public.terrain_distill_v04 aggregate --output training_runs/terrain_distill_v04
python -m training_public.terrain_distill_v04 test --output training_runs/terrain_distill_v04
```

[Config](../configs/terrain_distill_v04.json) · [BC model](../models/terrain_distill_bc_v04.npz) · [Correction model](../models/terrain_distill_dagger_v04.npz) · [Train receipt](../evidence/terrain_distill_v04_collection.json) · [Aggregation receipt](../evidence/terrain_distill_v04_aggregation_collection.json) · [Final paired evaluation](../evidence/terrain_distill_v04_test.json) · [Dataset shards](../datasets/README.md).
