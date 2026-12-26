# Risk-aware terrain-reference joint residual v0.5

Simulation-only learned 12-output neural residual around the publicly pinned 235D rough reference (the external reference remains frozen and is fetched separately under its original license). Original residual numerical NPZ and code Apache-2.0. No private project inputs, real robot deployment, physical safety or stand-up claim. The residual is not a stand-alone gait policy.

## Method
A 240→64→64→12 Tanh MLP observes the original 235-dimensional terrain-scan actor input, simulator cross-track position, sine/cosine of yaw, world lateral speed, and the shared course follower's cross-track integral. Native range rays and contact-point velocities are simulation proxies, not validated physical sensors. The original calibrated joint ordering, shared guidance, measured scan and torque envelope are unchanged. Output is bounded ±0.4 in reference raw action units, low-pass filtered (.65/.35) and ramped through startup before addition to the frozen reference target; there are no learned scalar speed knobs. At zero residual the exact reference trajectory is preserved (test). The frozen reference remains required for inference.

PPO uses a zero-mean output head, logstd −1.5, lr 2.5e-4, rollout 512, batch 128, 4 epochs, gamma .995, GAE .95. Reward emphasizes forward progress, cross-track and yaw error, lateral and angular tracking, a quadratic corridor-margin penalty beyond |y|=.28 m, snag/contact force, tangential slip, smoother target correction and terminal success/fall/exit/stall. The terrain family and layout seed are sampled by a deterministic training RNG over [50M,51M); the 73 completed training episodes had 73 distinct seeds. The config predeclares separate validation (12 cases) and test (18 cases), no result-based tuning. A candidate is eligible only if it strictly improves total completion over BOTH frozen and rough reference, while never increasing falls or exits in any family relative to either. Baseline is preserved if validation or final test safety gate fails.

## Reproduction
```sh
python -m pip install -r requirements-residual.txt
python -m benchmark.fetch_assets
python -m training_public.terrain_yaw_v05 --reference-cache .asset_cache/rough_reference_v04 --output training_runs/terrain_yaw_v05
python -m training_public.terrain_yaw_v05 --reference-cache .asset_cache/rough_reference_v04 --checkpoint models/terrain_yaw_v05.npz --output training_runs/terrain_yaw_v05_replay
python -m unittest discover -s tests -p test_terrain_yaw_v05.py -v
```
The NPZ contains six bounded-shape numerical affine arrays (pickle disabled, finite validated). Export deterministic predictions are checked against SB3. The reference zero-residual path is tested against the underlying guided reference.

## Actual measured results

24,576 native PPO transitions; 73 completed training episodes, 49 successes and 10 falls.

| Split/family | Frozen success/fall/exit | Reference success/fall/exit | Residual success/fall/exit |
|---|---:|---:|---:|
| validation/all | 1/4/0 | 5/2/3 | 8/3/0 |
| validation/fixed | 1/1/0 | 3/0/1 | 4/0/0 |
| validation/perturbed | 0/1/0 | 2/1/1 | 2/1/0 |
| validation/irregular | 0/2/0 | 0/1/1 | 2/2/0 |
| test/all | 6/7/0 | 10/3/3 | 15/1/1 |
| test/fixed | 2/1/0 | 4/0/1 | 5/1/0 |
| test/perturbed | 2/3/0 | 4/1/0 | 5/0/1 |
| test/irregular | 2/3/0 | 2/2/2 | 5/0/0 |

Validation candidate achieved 8/12 vs reference 5/12 and frozen 1/12, with all three reference exits removed, but irregular reference falls increased 1→2. Independent test completion 15/18 vs reference 10/18 and frozen 6/18; falls 1 vs 3 and 7, corridor exits 1 vs 3 and 0. Fixed reference falls 0→1 and perturbed exits 0→1 versus both references. The predeclared strict gate fails on both splits, so do not promote the residual. This is strongly promising but still experimental, and the frozen default is unchanged.

- frozen: mean absolute cross-track 0.0602 m; mean absolute yaw 0.1278 rad.
- reference: mean absolute cross-track 0.1720 m; mean absolute yaw 0.1900 rad.
- residual: mean absolute cross-track 0.1226 m; mean absolute yaw 0.1386 rad.

Complete per-case and training receipt: `evidence/terrain_yaw_v05.json`, curve `evidence/terrain_yaw_v05_training_curve.csv`. Checkpoint SHA-256: `410356ba2e90fb23cf226c6fdc5f921d835aff075b033358cd2af46407737051`. Three unit/native tests passed. Exported NPZ was loaded for all validation/test evaluation and parity against SB3 was verified.
