# Research training and competition implementations

This release includes project-owned competition-era implementations, not just the third-party locomotion inference baseline. The original code may be published; the old competition dataset, pretrained private actor, model checkpoints, official scene/renderer files, and private evaluation receipts are **not** redistributed. Therefore two paths are separated:

1. **Public-scene reproducible training:** new native MuJoCo teacher observations from hash-pinned public assets; actual original supervised trainers and a new residual-PPO adapter can be run without the private competition files.
2. **Competition research code:** original source organized under `sim/v9`, `sim/v12` and selected `training_reference` snapshots. Input assets/checkpoints must be supplied by an authorized user. Their presence does not imply that the historical run was reproduced or that a contest submission passed.

## Research architecture and paper connection

| Direction | Code and actual training task | Research basis / boundary |
|---|---|---|
| Geometry-supervised traversability | [SupportPerception](../sim/v12/support_perception.py), [trainer](../sim/v12/train_support_perception.py), [oracle labels](../sim/v12/visual_support_data.py): RGB64 CNN, 72 ranges/validity and projected gravity; 3 independent corridors × unsafe/supported/unknown; weighted CE and false-supported counts. | Geometry-supervised perception. Privileged scene geometry generates labels only; no certified support guarantee. |
| Recurrent behavioral cloning | [NavSequence and one-step GRU](../sim/v12/navigation_gru.py), [training](../sim/v12/train_navigation_gru.py): frozen 64D image features + 150D legal sensor features, GRU24, command/terminal/stage/velocity heads. | Behavior cloning; auxiliary training targets are not runtime inputs. |
| DAgger-style offline correction | [Heading repair trainer](../sim/v12/train_heading_navigation.py), [relative navigation](../sim/v12/relative_navigation.py), [teacher collector](../training_reference/heading_v3/teacher_collection_source.py): teacher re-labeling along recorded student/correction trajectories, IMU heading compensation; includes reverse, observation noise, temporal resampling and auxiliary losses. | [Ross et al., DAgger (2011)](https://proceedings.mlr.press/v15/ross11a.html). Offline aggregation/repair is inspired by the paper, not a claim of complete DAgger replication. [NoMaD](https://arxiv.org/abs/2310.07896) informs local waypoint/navigation interface discussion; the project does not implement its Transformer/diffusion policy. |
| Residual RL and policy adaptation | [Original RSL-RL down-slope PPO](../sim/v12/train_descent_residual.py), [gated residual](../sim/v12/descent_residual.py), [remote MuJoCo worker](../sim/v12/descent_physics_worker.py). Frozen phase base, small posture-gated correction trained by PPO. | [Residual RL](https://arxiv.org/abs/1812.03201), [PPO](https://arxiv.org/abs/1707.06347). [RMA](https://ashish-kmr.github.io/rma-legged-robots/) motivates separate base and adaptation, not a reproduction of RMA's extrinsics estimator. |
| Function-preserving visual expansion | [Expanded encoder](../sim/v12/expanded_navigation_features.py), [public Net2Wider initializer](../training_public/net2wider.py): widened conv channels with an unchanged 64D feature interface and input-weight division after duplication. | [Net2Net (2015)](https://arxiv.org/abs/1511.05641). Initialization parity only; expanded capability requires training and evaluation. |
| Compact deployment / distillation | [Standard-agent teacher supervision](../sim/v9/train_standard_agent.py), [MoE arithmetic core](../sim/v12/full_moe_allowed_core.py), [compact graph transformation](../sim/v9/compact_onnx.py), recurrent NavStep and [export utilities](../sim/v12/export_descent_motion.py). | Constrained graph and recurrent-history experiments; no assertion that compressed external-history reconstruction is lossless or that historical models meet competition constraints. |
| Benchmark target detection | [RGB64 dense detector](../sim/v9/train_football_detector.py), [PBR fine-tune](../sim/v12/train_pbr_football.py), [box-head GIoU fitting](../training_reference/target_adapter/fit_box_giou.py). | [GIoU](https://openaccess.thecvf.com/content_CVPR_2019/html/Rezatofighi_Generalized_Intersection_Over_Union_A_Metric_and_a_Loss_for_CVPR_2019_paper.html). Original code names the contest's target object as football; it is a detection target in the rescue-navigation benchmark, not a soccer-robot project or a victim detector. |

### Data flow

```mermaid
flowchart LR
  A[Public MuJoCo scenes] --> B[Go2 + public PPO locomotion]
  B --> C[Oracle A* teacher rollouts]
  C --> D[RGB64 / 72 ray ranges / IMU]
  C --> E[Oracle corridor labels and teacher commands]
  D --> F[Support CNN]
  E --> F
  F --> G[Frozen RGB embedding + GRU]
  E --> G
  G --> H[Offline validation / future student rollouts]
  B --> I[Bounded residual PPO]
  I --> J[Separate held-out seed evaluation]
```

Every training run produces its own dataset, model and metrics. Generated outputs are excluded from Git by default.

## Public-scene training: actual commands

Install Python 3.12, Git, and CPU Torch along with simulator requirements. Offscreen rendering on Linux needs working EGL (or a suitable OSMesa installation). For GPU PyTorch, choose a compatible official PyTorch distribution.

```bash
python -m pip install -r requirements-training.txt
python -m benchmark.fetch_assets
MUJOCO_GL=egl python -m training_public.collect --output training_runs/public_data --train-scenes open detour --train-seeds 11 --validation-scenes slalom --validation-seeds 33
python -m sim.v12.train_support_perception --data training_runs/public_data --output training_runs/support --steps 200 --batch 32 --threads 2
python -m sim.v12.train_navigation_gru --report training_runs/public_data/train/open_s11.json --report training_runs/public_data/train/detour_s11.json --validation-report training_runs/public_data/validation/slalom_s33.json --encoder training_runs/support/perception.pt --motion-model .asset_cache/policy/exported/policy.onnx --output training_runs/nav_gru --updates 100
python -m training_public.net2wider --encoder training_runs/support/perception.pt --output training_runs/wider
python -m pip install -r requirements-residual.txt
python -m training_public.residual_ppo --output training_runs/residual --steps 2048
```

Training scripts reject pre-existing output folders; choose new folder names for subsequent runs. The collector writes RGB CHW `uint8`, 189-value sensor observation, frame indices, teacher commands, measured pose traces and terminal annotations to the original trainer's input schema (generated data only). It uses a new forward camera and reduced horizontal ray contract; it does not claim exact contest sensor equivalence. It stores every rollout with a success/failure receipt, but the nav trainer accepts only completed teachers with sufficient terminal examples.

## Newly executed training verification

[Public-safe machine-readable evidence](../evidence/training_smoke.json) (2026-12-25):

| Run | Actual result | Limitations |
|---|---|---|
| MuJoCo teacher collection | 3 completed teacher trajectories, 465 RGB frames; 293 train (open/detour seed 11), 172 validation (slalom seed 33) | Teacher oracle uses known layout; small non-overlapping example, not benchmark dataset or learner closed-loop results. |
| Original support CNN | 200 updates; 53,137 parameters; validation accuracy 97.48% | False-support 13/13 unsafe or unknown corridor labels; severe class imbalance. **Not safe to deploy**. Balance more unsafe examples and evaluate margins before use. |
| Original GRU BC | 100 updates; 41,255 trainable parameters; normalized command MSE 0.6906 → 0.2845 on one held-out teacher trajectory | No goal confirmations (true or false); offline loss only, not autonomous success or robust stopping. |
| Net2Wider | 43,304 → 636,096 encoder parameters, 16 probes; FP32 max difference 3.05e−5, FP64 6.68e−13 | Numerically preserved initialization within stated tolerances, not improved model performance. |
| New public residual PPO | 2,048 environment steps on rubble, three evaluation seeds. Frozen base 2/3 falls; trained residual 1/3 falls; both 0/3 reach goal. | Smoke run only; no rescue or locomotion success claim. Different baseline from original RSL-RL trainer. |

Do not present these new smoke results as historical contest results or real-robot tests. To develop further: collect multiple procedurally varied layout/seed groups, include failure/unsafe and unknown corridors, keep a scene-level holdout, evaluate loaded student policy in closed loop, collect corrections, and repeat residual training across independent training seeds.

## Competition-specific reproduction

```bash
python -m pip install -r requirements-competition-extra.txt
python -m sim.v12.visual_support_data --help
python -m sim.v12.train_heading_navigation --help
python -m sim.v12.train_descent_residual --help
python -m sim.v9.train_standard_agent --help
python -m sim.v12.train_pbr_football --help
```

- `--task` refers to the original authorized task folder (scene/manifest/sensors/contract). Heading repair reads a task from an episode report or `GO2_COMPETITION_TASK`; the original correction heuristics refer to the competition layout and are not suitable for arbitrary public maps unchanged.
- PPO's `--pool`, `--actor`, `--support`, `--slope-parameters` require compatible locally supplied assets; `GO2_PHYSICS_PYTHON` can select a separate simulator interpreter. Only CLI and compilation have been validated on this release; original training environment and weights are not distributed.
- Exports that rely on archived external definitions/checkpoints take `GO2_MOE_ARTIFACTS`, `GO2_NAV_RUN`, `GO2_REVERSE_NAV_DEFINITION`, or `GO2_EXPORT_FIXTURE`. Some required archived components are not included; these are research references, not guaranteed standalone exports.
- The source snapshots under `training_reference` preserve additional teacher/label/heading/target fitting implementations. They may depend on contest-provided assets. No contest scene, checkpoint, private run metadata or score is bundled.
