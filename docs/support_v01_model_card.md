# SupportPerception v0.1 — simulation-only corridor classification

## Intended use and limits

This project-owned checkpoint reuses the original `sim.v12.support_perception.SupportPerception` architecture. It predicts three independent corridor states (right, centre, left; angular offsets −0.48, 0 and +0.48 rad) from first-person RGB at 64×64, 72 horizontal 360° MuJoCo ray distances in metres, ray-validity flags and projected gravity. Geometry/pose/scene IDs are used only for generation and labels and are **not** network inputs. There is no third-party policy initialization.

The data consist of **static sensor snapshots**, not teacher rollouts or proof of walkability. A procedurally generated raised rectangular platform contains randomly positioned, coloured low rubble blocks and tall obstacles. The label oracle samples a short swept corridor 0.25–0.9 m ahead and ±0.16 m across: a block intersection is unsafe, a corridor extending beyond the platform is unknown, and the remainder is supported. A supported output has no guarantee of dynamics, surface stability or valid footholds. Platform edges are an example of geometric unknown, not a comprehensive sensor-occlusion model. The model is not validated on real robots, unseen object families, rubble physics, moving obstacles, poor visibility, sensor faults or alternative camera/ray geometry. It is not a safety controller, and cannot replace independent collision detection, terrain estimation, recovery, or emergency stop.

## Data protocol

Scene groups are generated from disjoint seeds in `training_public/support_v01.json`: 10 training, 4 calibration and 4 test layouts. Sampling alternates interior, approach-to-obstacle and approach-to-edge poses, retaining the target class at each sampled pose. This is intentionally enriched hard-negative evaluation and does not represent the natural prevalence of hazards. Classes are counted per corridor, not per frame; corridor predictions within each frame and scene are correlated. Do not interpret the number of corridor labels as independent trials.

Scene assets are fetched by immutable hash using the public asset lock. Only the actual original model's newly trained tensors are distributed; no MuJoCo Menagerie meshes, third-party PPO checkpoint, private contest data or physical logs are included. Derived XML is transient and the data are regenerated using the published code.

## Training and evaluation

The architecture is trained from scratch using weighted cross entropy and AdamW with fixed seed and epoch count. A rejection threshold on the supported probability is selected on calibration scenes only by maximizing supported recall subject to independent calibration unsafe and unknown false-supported rates ≤2.5%. If no useful threshold meets this constraint, abstention-all is available. Rejected supported argmax decisions map to unknown; unsafe argmax remains unsafe. Test scenes are opened only after selecting the threshold. The full three-class confusion matrix, counts, supported precision and recall, unsafe and unknown false-supported rates, per-scene results, and training loss are reported in `evidence/support_v01_results.json`. These are empirical test rates, not a statistical safety bound; conservative rejection does not establish zero risk.

## Reproduction

From repository root, install its pinned training dependencies (`pip install -r requirements-training.txt`). Use EGL/OpenGL availability compatible with native MuJoCo RGB rendering (CPU software EGL is supported but slow).

```bash
python -m benchmark.fetch_assets
MUJOCO_GL=egl python -m training_public.support_v01 generate --data training_runs/support_v01_data
python -m training_public.support_v01 train --data training_runs/support_v01_data --output training_runs/support_v01_run
python -m unittest discover -s tests -p test_support_v01.py
```

Generation writes train/calibration/test NPZ files and a scene manifest. Existing output directories are refused to avoid accidental overwriting. The training run writes the weights NPZ (strictly numeric arrays with no pickle), the configuration, all metrics and loss history. Floating-point and rendering differences across hardware/software can slightly affect results. No GPU is required. Load via `training_public.support_v01_inference.load_support` and pass the calibrated threshold from the evidence file to `classify`; use RGB float in [0,1] and metres/ray validity/gravity contract described above. Never silently substitute the model's uncalibrated margin for this probability gate.

Code and the project's newly trained tensor artifact use Apache-2.0 (see repository LICENSE); separately fetched assets retain their original licenses and are not incorporated into the checkpoint.

## Actual run results (45 epochs; CPU)

| Split | Scene groups | Frames | Unsafe labels | Supported labels | Unknown labels |
|---|---:|---:|---:|---:|---:|
| Train | 10 | 1,440 | 1,298 | 1,572 | 1,450 |
| Calibration | 4 | 576 | 552 | 608 | 568 |
| Independent test | 4 | 576 | 502 | 623 | 603 |
| Total | 18 | 2,592 | 2,352 | 2,803 | 2,621 |

| Independent test metric | Raw argmax | Calibration-selected gate (p ≥ 0.935) |
|---|---:|---:|
| Unsafe incorrectly supported | 186/502 (37.05%) | 11/502 (2.19%) |
| Unknown incorrectly supported | 9/603 (1.49%) | 0/603 (0%) |
| Supported recall | 458/623 (73.52%) | 45/623 (7.22%) |
| Supported precision | 458/653 (70.14%) | 45/56 (80.36%) |
| Three-class accuracy | 77.55% | 54.17% |

Training loss fell from 0.9828 to 0.2764. The calibrated test false-supported rate is lower than raw argmax, but recall is severely limited. Individual scene unsafe false-supported rates span 0.83–3.23%; aggregate calibration constraints do not imply each layout meets them. This model remains **an experimental baseline, not a solved support-perception system**. It should not be connected to locomotion as the sole support gate. Compared with the prior 465-frame exercise, this is a different static-snapshot protocol and cannot be treated as a direct same-test improvement. Next work requires geometry-sensitive downward sensing, varied pitch/roll and camera degradation, obstacle-type-stratified evaluation and a separately collected dynamic-scene holdout.

Weights: `models/support_v01_weights.npz`. The actual results and file hashes are recorded in `evidence/support_v01_results.json`; a contact sheet of native MuJoCo training samples is at `evidence/support_v01_examples.png`. Unit tests for geometry labelling, abstention and strict checkpoint loading passed (3/3).
