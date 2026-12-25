# Original sensor-fusion GRU, new public training v0.1

The original recurrent command/stage/stop/velocity model is trained on newly generated native MuJoCo RGB and sensor reports using the project-trained support encoder. 8 completed teacher episodes (1,130 frames; open/detour seeds 11,22,44,55) are used for training; slalom seed 33 selects the checkpoint, seed 77 is independent offline testing, and seed 66 timed out and is retained in the dataset receipt but excluded from cloning. Total 11 episodes and 1,670 frames. 400 updates, 41,255 trainable parameters. Held-out seed 77 normalized command MSE 0.09665, command MAE 0.0662/0.0472/0.1581, stage accuracy 25.60%, zero false confirmations and zero true confirmations; terminal detection is unresolved. Not closed-loop evidence.

```bash
MUJOCO_GL=egl python -m training_public.collect --output training_runs/native_data --train-seeds 11 22 44 55 --validation-seeds 33 66 77
python -m training_public.native_gru_v01 --data training_runs/native_data --support models/support_v01_weights.npz --motion .asset_cache/policy/exported/policy.onnx --output training_runs/native_fit
```

[NPZ checkpoint](../models/native_gru_v01.npz) · [Data receipt](../evidence/native_gru_v01_dataset.json) · [Training curve and held-out results](../evidence/native_gru_v01_training.json). Newly generated tensors only, Apache-2.0. For research reproduction, not robot control. Reconstruct with the same `sim.v12.train_navigation_gru.NavSequence` architecture and strict shape/dtype validation; its separately loaded encoder is the support v0.1 checkpoint.
