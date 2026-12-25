# DAgger-style navigation correction v0.1

Starting from the goal-conditioned GRU, we executed 12 mixed teacher/student native MuJoCo episodes on four development layout seeds 900–903 and robot seeds 14,25,36. A deterministic ray-based teacher provided heading labels at every visited state; 85% teacher actions were sampled during collection. 1,810 labelled timesteps produce 365 overlapping 32-step sequences; 400 AdamW updates mix them with original analytical examples. This is a controlled DAgger-inspired correction run, not the full iterative DAgger algorithm.

Independent layout seeds 1005–1007 × robot seeds 401,502,603: initial raw GRU 0/9 and adapted raw GRU 0/9; adapted hybrid 9/9. Mean raw goal error 2.944→2.931 m. The correction has not solved raw closed-loop navigation; hybrid still relies on deterministic safety/goal tracking.

```bash
python -m training_public.nav_dagger_v01 --weights models/nav_v01.npz --output training_runs/dagger_reproduce
python -m training_public.nav_v01 evaluate --weights models/nav_dagger_v01.npz --scenes holdout_1005 holdout_1006 holdout_1007 --seeds 401 502 603 --methods learned_raw learned_hybrid --output training_runs/dagger_eval.json
```

[NPZ checkpoint](../models/nav_dagger_v01.npz), [dataset](../datasets/nav_dagger_v01.npz), [collection](../evidence/nav_dagger_v01_collection.json), [training](../evidence/nav_dagger_v01_training.json), [before](../evidence/nav_dagger_before.json), [after](../evidence/nav_dagger_after.json). Same architecture and license as [navigation model](NAV_V01_MODEL_CARD.md).
