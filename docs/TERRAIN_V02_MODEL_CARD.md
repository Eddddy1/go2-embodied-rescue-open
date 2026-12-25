# Ray-based conservative residual v0.2

## Scope and dependencies

A new compact, simulator-only terrain residual learned from reproducible, synthetic MuJoCo trajectories. It neither embeds the public pretrained PPO actor nor replaces it. The original BSD-3-Clause Go2 assets and frozen locomotion actor are fetched under the pinned asset lock; project-owned residual code and NPZ coefficients are Apache-2.0. No private assets, training corpus, or real robot tests.

The corrected-frame v0.1 model improved nominal strips but degraded perturbed trials, motivating this conservative intervention policy. The legacy model-card results use different seeds and are not pooled with the v0.2 evaluation.

## Sensing, intervention, and training

The six downward range rays at planar forward offsets -0.25, 0, .15, .30, .45 and .60 m are aligned to body yaw. Each range samples the physical collider surface through MuJoCo's `mj_ray` API (world floor and terrain collision groups only). Height relative to the simulated floor datum is inferred from ray origin and measured distance, and scaled by .13 m. There is no use of the strip coordinates/heights array for the actor's observations. The test explicitly changes the old scene array and verifies that ray output stays unchanged. The scanner still receives simulator pose, and samples a sparse sagittal profile with exact rays: there is no independent camera/LiDAR localization, depth-estimation, sensor-noise or occlusion robustness claim.

Observations retain corrected-frame proprioception, cross-track position, longitudinal velocity, and no-progress watchdog. The residual only acts on sensed terrain under normal upright conditions, after initialization, and after a learned no-progress onset (20–70 updates). A learned bounded slow/advance pulse is used as stall mitigation; a learned tilt-triggered speed reduction can intervene earlier. The safety fallback is zero residual when observations are missing/nonfinite, terrain is flat, or upright rotation element drops below 0.70. The frozen actor continues, so this is not an independent emergency-stop or proven fall-prevention controller. Physical self-righting is not modeled or verified. There are bilateral front/rear thigh/calf residuals, bounded at ±.15 rad, velocity residuals ±.25 m/s longitudinal, ±.15 m/s lateral and ±.3 rad/s yaw. Motor PD and torque limits remain in the corrected base implementation.

The 10-parameter policy uses cross-entropy search, five generations × eight candidate vectors × ten training episodes per candidate (400 native rollouts), five fixed and five independently perturbed training seeds. Each generation includes a zero residual and the incumbent. The optimization score combines success, capped forward progress, fall and corridor penalties, lateral error and residual activation penalty. Selection uses those train seeds only. Test seeds are predeclared in `training_public/terrain_v02.json` and are disjoint from train seeds, prior v0.1 seeds, and development probes.

Perturbed test and training courses independently jitter strip centers ±0.075 m, strip heights by [0.85, 1.12] and world ground/terrain sliding friction uniformly [0.75, 1.15]. Fixed terrain uses .9 friction. Both retain independently randomized initial pose. All compare the same corrected frame, physics, ray environment and strict bounds. Success requires x≥3.25 m, x<5 m, |y|<.35 m without fall; |y|>.8 m, x<-.5 m, x≥5 m are course departure, while upright/base-height fall and 200 consecutive no-progress updates terminate as before. Time limit 20 seconds.

## Reproduction

```sh
python -m pip install -r requirements-residual.txt
python -m benchmark.fetch_assets
python -m training_public.terrain_v02 --output training_runs/terrain_v02
python -m training_public.terrain_v02 --checkpoint models/terrain_v02.npz --output training_runs/terrain_v02_replay
python -m unittest discover -s tests -p test_terrain_v02.py -v
```

NPZ contains ten float32 coefficients, verified finite and bounded; `np.load(..., allow_pickle=False)`. No executable serialized objects. Training-trajectory receipt and objective curve are exported as JSON/CSV.

## Measured results

| Terrain | Frozen success | Residual success | Frozen falls | Residual falls | Frozen stalls | Residual stalls | Mean max X (baseline→residual) |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed_rubble | 3/8 | 3/8 | 0 | 0 | 5 | 5 | 2.168→2.168 m |
| perturbed_rubble | 4/8 | 4/8 | 1 | 1 | 3 | 3 | 2.270→2.260 m |

On the 10 training episodes, the chosen residual has 2 successes and 0 falls versus the zero-baseline’s 2 successes and 2 falls, at the cost of two additional stalls. On the fresh 16 evaluation episodes, success and failure counts are unchanged: 7/16 successes, 1/16 falls and 8/16 stalls. Thus the safety-oriented training score improved, but the test data provide no observed completion or fall reduction. Stall intervention did not reliably restart motion. These are negative/neutral results, not a claim of better terrain generalization. No test-dependent selection or tuning was performed.

CEM objective and training success/fall count by generation: `evidence/terrain_v02_learning_curve.csv`. Per-trial receipts: `evidence/terrain_v02.json`. SHA-256 checkpoint: `a50e4e43ff7c46804a2fb11b288742d0985b80d43330c6bec7b81c10d9131dfe`.
