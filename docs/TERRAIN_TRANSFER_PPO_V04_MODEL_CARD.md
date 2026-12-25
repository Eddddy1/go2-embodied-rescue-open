# v0.4 direct full-actor terrain-scan PPO transfer

## Policy and initialization

A new project fine-tuned **full low-level actor**, not added per-leg residual and not a command-speed knob. The pinned Apache-2.0 third-party [235D terrain-scan reference](ROUGH_REFERENCE_V04_MODEL_CARD.md) is transferred into a PyTorch 235→512→256→128→12 ELU actor. Original ONNX Gemm affine arrays initialize every actor layer, while the value network starts randomly. The new numeric checkpoint is a derivative of that attributed source (see [NOTICE](../NOTICE)), not an independently trained-from-scratch actor. The original source ONNX stays in the external hash-pinned cache.

On a native initial observation, maximum absolute raw action difference between ONNX and transferred Torch actor was **8.34×10⁻⁷**. Initial PPO actor mean is also asserted within 1e-4. Metrics are simulation only; source joint order was established by flat development screening, not independently verified PhysX metadata. Use the same shared world-to-body command follower, measured 187-ray height scan, velocity/proprioception and previous raw action; no oracle layout sampled. Ground-truth simulator body state is used as a measurement proxy, and contact forces are native simulator values. The policy directly outputs 12 position targets; no frozen lower-layer policy is required for the transferred actor.

## Training

CPU SB3 PPO, 18,432 actual native steps, 3 parallel environments (fixed/perturbed/irregular), 256 steps/worker per rollout, 128 batch, 4 epochs, lr 2.5e−5, clip .12, gamma .995, log std −2.5. Separate deterministic seed namespaces (48k, 58k, 68k). Train on forward progress, speed tracking, upright, lateral error, measured non-foot strip-contact normals and terminal outcomes, with direct action clip ±16. Source PD and torque envelope remain. 55 completed training episodes (31 reaches, 11 falls); others include stalls/corridor, plus unfinished episodes. All 18,432 environment steps count regardless of episode completion. No test cases used in training. Single run, no exhaustive hyperparameter search.

## Independent validation and held-out results

All arms use the shared command protocol from the qualified reference interface. Independent 9-case validation: frozen blind baseline 3 successes, 4 falls, 0 exits; external teacher 5 successes, 0 falls, 3 exits; transferred actor 5 successes, 1 fall, 1 exit. The predeclared gate requires improved aggregate completion and no fall/corridor increase **per family** versus frozen; transferred actor increases fixed-family corridor exits (0→1), so baseline remains selected before test.

| Fresh held-out family | Frozen success/falls/exits | External teacher success/falls/exits | PPO transfer success/falls/exits |
|---|---:|---:|---:|
| Fixed | 0/6, 0, 0 | 5/6, 1, 0 | 4/6, 1, 1 |
| Perturbed | 2/6, 3, 0 | 5/6, 1, 0 | 3/6, 1, 2 |
| Irregular | 0/6, 5, 0 | 2/6, 3, 0 | 1/6, 0, 4 |
| **All** | **2/18, 8, 0** | **12/18, 5, 0** | **8/18, 2, 7** |

The warm-start full actor provides a viable direct learned low-level policy where scratch distillation did not. Versus the frozen baseline it raises completion and reduces falls substantially; however, many failures shift from falls/stalls to corridor departures, completion regresses versus the matched external teacher and fixed-family falls increase. **It is not promoted.** The teacher also fails fixed-family fall non-regression against baseline. No test-dependent selection or further tuning. The recorded eval return for teacher/transfer is zero by design (training reward disabled during evaluation), therefore only outcome and physical metrics are compared, not return values.

## Reproduce

```bash
python -m pip install -r requirements-residual.txt
python -m benchmark.fetch_assets
python -m training_public.terrain_transfer_ppo_v04 --output training_runs/terrain_transfer_ppo_v04
python -m training_public.terrain_transfer_ppo_v04 --checkpoint models/terrain_transfer_ppo_v04.npz --output training_runs/terrain_transfer_v04_replay
```

[Config](../configs/terrain_transfer_ppo_v04.json) · [numeric full actor](../models/terrain_transfer_ppo_v04.npz) · [training receipt](../evidence/terrain_transfer_ppo_v04_training.json) · [validation/test](../evidence/terrain_transfer_ppo_v04.json). No unsafe model deserialization, no real robot control. Low-level fall termination is not self-righting.
