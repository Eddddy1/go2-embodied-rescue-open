# v0.6 combined terrain guidance and learned contact-risk residual

Native MuJoCo simulation research only. The public pinned 235D terrain reference is frozen and requires the existing attributed artifact lock. The v0.5 guidance and residual checkpoints remain unchanged. v0.6 numeric residual and source are project-owned Apache-2.0; third-party attribution and licenses remain under their original terms. No real robot use, physical safety guarantee, or sensor-transfer claim.

## Matched design

Six arms, identical generated terrain seeds and strict course limits:
1. Frozen 45D actor with shared guidance.
2. Frozen 235D terrain reference with shared guidance.
3. 235D reference with existing v0.5 decoupled guidance.
4. 235D reference and existing v0.5 learned joint residual with shared guidance.
5. **Actual combination:** same decoupled guidance plus existing v0.5 learned residual, unchanged.
6. New contact-risk-aware learned residual with that same decoupled guidance.

The new MLP has 252 inputs, two 64-unit Tanh layers and 12 joint corrections. It extends the v0.5 actor's 240 observations with 4 loaded-foot normal force proxies, 4 tangential slip proxies and 4 per-leg non-foot collision-force estimates, derived from actual MuJoCo contact Jacobians. Its initialization copies the v0.5 actor weights, zeroing the 12 new input columns, so mean actions initially match v0.5 on the same observations (verified before learning). This is not a new full locomotion policy; the original 235D reference is still required. No action outside the v0.5 residual bounds, no abrupt braking or post-fall autonomous recovery.

The risk reward adds a graded upright penalty before fall termination, roll/pitch angular rate, nonfoot collision force, slipping, and stronger terminal fall and corridor-exit costs to the v0.5 lateral/yaw tracking objective. It targets both fixed-terrain fall risk and lateral exits; measurements are simulation contact/pose proxies, not validated robot sensors. Separate seed namespace [60M,61M) for training, 9 fresh validation and 15 fresh test conditions (3 and 5 per each of the same three terrain families) predeclared in the config. The old observed regression seeds are excluded. Each policy arm evaluates the same test conditions; no post-test selection. The new candidate must strictly improve aggregate completion and exhibit no family-specific fall/exit increase compared with BOTH frozen and measured terrain reference on both validation and test to qualify. Prior default is unchanged in this experimental module.

## Reproduction

```sh
python -m pip install -r requirements-residual.txt
python -m benchmark.fetch_assets
python -m training_public.terrain_combined_v06 --reference-cache .asset_cache/rough_reference_v04 --output training_runs/terrain_combined_v06
python -m training_public.terrain_combined_v06 --reference-cache .asset_cache/rough_reference_v04 --checkpoint models/terrain_combined_v06.npz --output training_runs/terrain_combined_v06_replay
python -m unittest discover -s tests -p test_terrain_combined_v06.py -v
```

PPO 24,576 native transitions, rollout 512, batch 128, 4 epochs, lr 0.00015, gamma .995, GAE .95, logstd −1.8. Checkpoint contains bounded-shape affine arrays, finite validated and pickle disabled. Zero-residual decoupled path tested for exact native trajectory parity; export checked against SB3 and the loaded numeric checkpoint performs primary evaluation.

## Actual results

24,576 native transitions; 74 completed train episodes, 55 successes, 11 falls, 0 exits. Matched metrics success/fall/exit:

| Split / family | frozen | reference | decoupled | v05_residual | combined_v05 | contact_risk_v06 |
|---|---:|---:|---:|---:|---:|---:|
| validation/all | 3/3/0 | 3/2/4 | 7/1/0 | 8/1/0 | 7/2/0 | 7/1/0 |
| validation/fixed | 1/0/0 | 2/0/1 | 3/0/0 | 3/0/0 | 3/0/0 | 3/0/0 |
| validation/perturbed | 2/1/0 | 1/1/1 | 3/0/0 | 3/0/0 | 2/1/0 | 3/0/0 |
| validation/irregular | 0/2/0 | 0/1/2 | 1/1/0 | 2/1/0 | 2/1/0 | 1/1/0 |
| test/all | 4/7/0 | 6/4/5 | 15/0/0 | 8/1/4 | 13/2/0 | 12/2/1 |
| test/fixed | 2/2/0 | 2/2/1 | 5/0/0 | 2/0/3 | 4/1/0 | 4/0/1 |
| test/perturbed | 1/2/0 | 1/0/4 | 5/0/0 | 3/0/1 | 5/0/0 | 5/0/0 |
| test/irregular | 1/3/0 | 3/2/0 | 5/0/0 | 3/1/0 | 4/1/0 | 3/2/0 |

New contact-risk candidate passes validation with 7/9 successes, 1 fall, 0 exits versus frozen 3/9 and reference 3/9. On fresh test it completes 12/15 (2 falls, 1 exit), but adds a fixed-family exit vs frozen, failing the declared strict gate; retain frozen default. The actual combined v05 arm reaches 13/15, 2 falls, no exits, reducing the learned-only arm’s 4 exits. The existing decoupled guidance alone reaches 15/15 with zero falls, exits, or stalls; this pre-existing comparator passed the same gate on validation/test. It is the strongest observed arm in this limited paired test and merits independent replication; no general terrain safety claim or automatic default change. New contact-risk training lowered fixed falls from combined 1→0 but exchanged one exit and increased irregular falls 1→2, so does not improve over decoupled alone.

- frozen: mean episode cross-track 0.0623 m; mean absolute yaw 0.0980 rad.
- reference: mean episode cross-track 0.1849 m; mean absolute yaw 0.1717 rad.
- decoupled: mean episode cross-track 0.0802 m; mean absolute yaw 0.0486 rad.
- v05_residual: mean episode cross-track 0.1444 m; mean absolute yaw 0.1602 rad.
- combined_v05: mean episode cross-track 0.0678 m; mean absolute yaw 0.0417 rad.
- contact_risk_v06: mean episode cross-track 0.0662 m; mean absolute yaw 0.0436 rad.

Evidence: `evidence/terrain_combined_v06.json` (raw per-case/episode), `evidence/terrain_combined_v06_training_curve.csv`. Three unit/native tests passed. Exported NPZ loaded for all candidate evaluations, tested against SB3 prediction parity. Checkpoint SHA-256: `3309403abdf5d58fca2488177be83191758553a11229dea7b85cd2acdeceab96`.
