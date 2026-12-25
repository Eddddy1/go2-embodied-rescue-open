# v0.4 — independent terrain-scan low-level reference diagnostic

## Provenance and I/O

External **research reference**, not a project-trained model: [Isaac Sim / Isaac Lab Go2 rough export](https://github.com/tatsuya-ogawa/IsaacSim_pretrained_models/tree/0af4c8bfd2d049e67ba99886c5e35d3e926a8248/unitree_go2_rough), Tatsuya Ogawa, upstream repository-owned artifacts Apache-2.0. Exact ONNX+external tensor data, configuration, license and notice fetched from immutable revision and verified against [SHA-256 lock](../assets/rough_reference_v04_lock.json). ONNX graph contains Gemm/ELU, one 1×235 float observation input, one 1×12 raw action output. Only numeric ONNX is loaded; no unsafe YAML or TorchScript. Upstream weights are not included in this repository.

The export's environment config reports 48 proprioceptive/command/history values (3 local linear velocity, 3 local angular velocity, 3 projected unit gravity, 3 commanded velocity, 12 relative joint angles, 12 relative joint velocities, 12 previous raw actions) + 187 height-scan values. All listed input scales are null; the height scan clips ±1 m. The pattern is 1.6×1.0 m at 0.1 m spacing with xy indexing (x varies fastest). Source [height_scan](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/envs/mdp/observations.py), [pattern](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/sensors/ray_caster/patterns/patterns.py), and [ray origins/pose](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/sensors/ray_caster/ray_caster.py) define yaw-aligned down rays, base z minus hit height minus .5, with ray origin elevated by 20 m. Our native MuJoCo rays exclude all robot collision geometry. No simulator layout array is read by policy; ideal simulator pose, range and floor are still used. Actuator action scale .25 rad, source defaults as in named Go2 joints, 25/0.5 PD, inferred speed-dependent DCMotor torque envelope from 23.5 Nm max and 30 rad/s limit. Inference period .02 s.

The ONNX metadata do not contain source joint names. Four plausible mappings were screened on three **flat development** seeds only, no held-out rough tests inspected. Type-major FL,FR,RL,RR progressed ~2.49–2.77 m upright before corridor exit (0/3 success); the other three each fell 3/3. Initial strict flat protocol did not qualify; no initial rough results were recorded. [Mapping receipt](../evidence/rough_reference_v04_mapping.json). Exact PhysX joint permutation has not been independently verified.

## Separate shared course-follower protocol

A follow-up used the strongest flat-development mapping and evaluated a shared world-to-body cross-track/yaw feedback controller (with and without integral), on **three fresh flat development seeds**. No-integral 0/3, integral 3/3, no falls. Select integral setting on development seeds, before test. All three terrain comparison arms now use the same course-command logic, including common startup, speed .7 m/s, body-frame transform, lateral bound ±.4 m/s and yaw bound ±.8. This changes the v0.3 course-command protocol; do not compare earlier v0.3 aggregate results as paired improvements.

The reference uses a real measured 187-ray scan. A matched-policy ablation replaces scan values with base-height-relative estimates for a flat plane (same weights, all other I/O and dynamics held fixed). The original 45D frozen blind baseline is a different external model. Physical source engines and torque envelopes differ across the two policies, so comparisons are transfer diagnostics, not training architecture ablations.

## Fresh paired native physics evaluation

24 distinct cases, 8 for each fixed, perturbed, irregular family; three policies per case; strict success x≥3.25 m, x<5, |y|<.35 without fall, corridor exit |y|>.8; 20 s limit.

| Family | Frozen success/falls/exits | 235D measured success/falls/exits | Plane-input ablation success/falls/exits |
|---|---:|---:|---:|
| Fixed | 4/8, 2, 0 | 6/8, 0, 2 | 6/8, 0, 1 |
| Perturbed | 4/8, 0, 1 | 4/8, 1, 3 | 7/8, 1, 0 |
| Irregular | 1/8, 4, 0 | 5/8, 1, 0 | 2/8, 3, 0 |
| **Total** | **9/24, 6, 1** | **15/24, 2, 5** | **15/24, 4, 1** |

The measured scan improves difficult irregular completion vs both baseline and matched reference plane-input ablation and cuts aggregate falls, but it increases corridor departures and perturbed falls. The plane ablation's aggregate completion is equal, with different failure modes. No candidate passes strict per-family safety gates. Keep the original frozen actor as default. No source policy or student is safe for physical deployment.

## Reproduce

```bash
python -m pip install -r requirements-residual.txt
python -m benchmark.fetch_assets
python -m training_public.rough_reference_v04 --output training_runs/rough_mapping
python -m training_public.rough_reference_guided_v04 --output training_runs/rough_guided
python -m unittest discover -s tests -p test_rough_reference_v04.py -v
```

[Reference lock](../assets/rough_reference_v04_lock.json) · [initial mapping screen](../evidence/rough_reference_v04_mapping.json) · [new paired experiment](../evidence/rough_reference_guided_v04.json) · [configs](../configs/rough_reference_guided_v04.json).

[Native replay](../assets/terrain_v04_demo.mp4): first completed irregular measured-scan case (seed4516), 421 control updates, 8.42 s physical time, strict goal reached; [replay receipt](../evidence/terrain_v04_demo_receipt.json) matches original test. The demonstration is a selected success, not an extra test.
