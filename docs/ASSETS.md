# Asset provenance and reproducibility

The project code is Apache-2.0. The robot model and learned locomotion actor are separate upstream works. They are deliberately **downloaded**, not vendored or relicensed.

| Asset | Immutable upstream revision | License and use |
|---|---|---|
| Unitree Go2 MJCF and 16 OBJ meshes | [MuJoCo Menagerie 0b8773ab](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/unitree_go2) | BSD-3-Clause, copyright/license retained. Physics model, not hardware drivers. |
| Rough locomotion PPO ONNX and external data | [DiasAiMaster d745846a](https://huggingface.co/diasAiMaster/unitree-go2-walk-rough-isaaclab/tree/d745846a54d9c101038158f7779cb163a16ebbed) | Model card explicitly declares BSD-3-Clause; direct upstream fetch retains card, config, and attribution. Not a project-trained policy. |
| Procedural obstacle and terrain scenes | `scenes/scenarios.json`, `benchmark/physics_benchmark.py` | Project original, Apache-2.0. No competition map, photo, texture or third-party geometry. |
| NumPy, MuJoCo, ONNX Runtime | `requirements*.txt` | External libraries installed independently under their own licenses. |

`assets/asset_lock.json` pins every file's source URL, revision, SHA-256 and size. All 22 dependencies are checked before simulation. The downloaded material lives under `.asset_cache/`, excluded from Git. Downloaded model-card and license files remain associated with their respective artifacts. Do not copy unlicensed private models or relicense external assets. This does not grant rights to third-party trademarks.

### Policy interface

The upstream 45-value observation contract is: body-frame angular velocity multiplied by 0.2 (3), projected unit gravity (3), commanded body velocity (3), relative joint position (12), joint velocity multiplied by 0.05 (12), previous raw action (12). Outputs: 12 relative position targets, action scale 0.25, PD gains 25/0.5, inference at 50 Hz. Our adapter uses named FL/FR/RL/RR joints and the corresponding named MuJoCo actuators; no vendor network stack.

The historical private trained Go2 policy and training data are excluded: redistribution was not established. This release reproduces the new, openly sourced baseline, not the exact historical competition solution.

### v0.4 terrain-scan reference and derived training

[Tatsuya Ogawa's Isaac Lab Go2 rough policy](https://github.com/tatsuya-ogawa/IsaacSim_pretrained_models/tree/0af4c8bfd2d049e67ba99886c5e35d3e926a8248/unitree_go2_rough) is a third-party PhysX/Isaac Sim research export. Repository-owned artifacts are declared Apache-2.0; source notice and license are fetched alongside the exact ONNX+external data and environment configuration using `assets/rough_reference_v04_lock.json`. The lock pins each source byte size and SHA-256. No third-party binary or Isaac Sim model is vendored. See [adapter/interface details](ROUGH_REFERENCE_V04_MODEL_CARD.md). `NOTICE` preserves attribution and distinguishes the new student arrays generated with teacher supervision. No unsafe YAML deserialization or TorchScript loading is needed.


## v0.6 recovery companion (download-only)

The pinned FR-Net repository Go2 companion **plain PPO** checkpoint is retrieved on demand by `training_public.terrain_getup_frnet_fetch_v06`. Source revision `85c872d9bef0a74716d8d3fb1e89606c8a42101e`, Git blob `59d35fd9d025f0c529de010c3c16ba61fdaff85a`, 5,867,563 bytes, SHA-256 `e19fb55a201b99c104018763d1354bf1a52d6d4e11752a75118f360b71faf505`. Both Git blob ID and SHA-256 checked before restricted weights-only loading. The upstream root BSD-3-Clause notice is preserved in [licenses/FR-Net-upstream-BSD-3-Clause.txt](../licenses/FR-Net-upstream-BSD-3-Clause.txt); no checkpoint-specific license was located, and no original teacher tensors are redistributed. The student is newly trained from native generated teacher action labels, with provenance and limitations in its [model card](terrain_getup_student_v06_model_card.md). The recovery result is simulator transfer, not source engine parity or full FR-Net model reproduction.

The v0.4 rough terrain reference downloader now retries transient raw CDN errors and falls back to pinned Git objects with the same SHA-256 lock; invalid cached or downloaded bytes always fail closed.
