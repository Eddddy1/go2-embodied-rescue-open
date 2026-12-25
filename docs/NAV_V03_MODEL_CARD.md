# Direct recurrent navigation v0.3 — rotated/multi-barrier generalization

The v0.2 project-owned GRU maps 72 local ray readings, their goal-frame transform, relative goal bearing/distance and previous velocity command to bounded continuous body commands. v0.3 preserves the exact architecture and **teacher-free learned high-level inference**, but expands the training layout distribution. The low-level motor commands still use the pinned, separately licensed frozen public PPO; ideal simulated body velocity and gyroscope integration from known initial pose still supply odometry. Neither the simulator's map nor obstacle coordinates are input to the student. A simple near-goal stop, startup ramp and command bounds are shared with v0.2. No physical deployment or safety-certified guarantee.

## Design and data

The four new-layout families are open with displaced goal, one rotated obstacle, two staggered rotated obstacles, and three successive offset/rotated obstacles. The goal varies x=3.8–4.05 m and y=±.55 m; start x/y±.25 m and yaw±.4 rad. They are more varied **static box layouts**, not arbitrary geometry, dynamic hazards or multi-room maze generalization. MuJoCo scenes place rotated collision geometry using quaternions; the analytical simulator's rays intersect the rotated hulls. Sensor noise 25 mm and 2.5% dropout are applied to native training and calibration; synthetic feature/action perturbations are applied in training only.

- 200 new train layout seeds, two kinematic teacher rollouts each = 400 episodes, 40,027 analytical timesteps. These are not physics demonstrations.
- 32 new native train layouts × 2 robot seeds = 64 completed teacher episodes, 9,610 labelled timesteps; 8 disjoint validation layouts, 8 completed trajectories and 1,199 timesteps.
- Fine-tune v0.2 BC with 1,200 AdamW updates using new kinematic/native data and only the published v0.2 train/aggregation arrays as rehearsal; v0.2 validation/test excluded.
- 16 new correction layouts × 2 robot seeds = 32 native mixed teacher/student episodes, 4,919 labelled timesteps. 40% teacher action probability. Further 700 updates. All mixed episodes reached the goal; these are not student-only performance.
- Selection based only on native validation normalized command MAE: BC update1200 (0.02524,0.06318,0.06256); correction update501 (0.02384,0.06217,0.06176). Tests not used to select checkpoints.

A data-memory defect was fixed: the prior NPZ loader decompressed full arrays once per episode and slices retained each full backing allocation. Load each compressed array once and retain views, then draw recurrent windows on demand instead of materializing the full window dataset. An exact shard/join parity test preserves original numeric arrays and episode boundaries; sharded native data are published for download.

## Paired final physics experiments

8 new layout seeds 3400–3407 × 3 robot seeds 1801–1803 × 5 policies = **120** native paired rollouts with identical initial pose/goal, range sensing, PPO, 38 s deadline, .35 m goal tolerance and hard contact/fall/boundary termination. The rule comparator gets the same measurements. No test-specific steering or tuning is performed.

| Policy | Success | Contact | Successful mean time | Successful mean travel |
|---|---:|---:|---:|---:|
| Rule teacher | 24/24 | 0 | 14.99 s | 4.532 m |
| Previous v0.2 BC | 23/24 | 1 | 17.41 s | 5.283 m |
| Previous v0.2 correction | 24/24 | 0 | 16.85 s | 5.107 m |
| v0.3 BC | **24/24** | 0 | 16.67 s | 5.033 m |
| v0.3 correction | **24/24** | 0 | 15.54 s | 4.683 m |

Both v0.3 checkpoints achieve 6/6 per family. v0.3 BC fixes a contact on new layout3406 seed1801 that v0.2 BC incurred; the prior correction already solved all 24. The new correction is about 7.8% faster and 8.3% shorter than the prior correction on the exact same successful trials, while the rule teacher remains more time-efficient. Small test-set size and distribution scope limit the conclusion.

## Reproducibility

```bash
python -m pip install -r requirements-training.txt
python -m benchmark.fetch_assets
python -m training_public.nav_v03 collect --output training_runs/nav_v03
python -m training_public.nav_v03 train --output training_runs/nav_v03
python -m training_public.nav_v03 aggregate --output training_runs/nav_v03
python -m training_public.nav_v03 test --output training_runs/nav_v03
python -m training_public.nav_v03 stress --output training_runs/nav_v03
python -m training_public.nav_v03 retention --output training_runs/nav_v03
python -m unittest discover -s tests -p test_nav_v03.py -v
```

[Config](../configs/learned_nav_v03.json) · [BC checkpoint](../models/nav_v03_bc.npz) · [Correction checkpoint](../models/nav_v03_dagger.npz) · [Collection](../evidence/nav_v03_collection.json) · [Training curve](../evidence/nav_v03_training_curve.svg) · [120 final tests](../evidence/nav_v03_closed_loop.json) · [Native data](../datasets/README.md). All project-generated numeric weights and data Apache-2.0; no third-party PPO checkpoint is embedded.

## Strong range-noise stress and previous-family retention

Eight independent stress layouts (3500–3507, robot seed1901), each with 60 mm Gaussian range noise and 6% random missing returns, are paired across all five policies (40 trials). Both v0.3 policies reach **8/8**, versus both v0.2 policies 7/8 (one obstacle contact per policy), and rule teacher 8/8. This supports improved robustness in this controlled noise regime, not real sensor robustness. Time only among successes is not a fair paired comparison with failed methods.

[Stress receipts](../evidence/nav_v03_stress.json).

Eight additional fresh **previous-family** layouts (3600–3607, robot seed2001) retain the v0.2 axis-aligned scene generator, goal and original initial pose range, with all five policies (40 rollouts). Both v0.3 policies reach 8/8; previous v0.2 BC reaches 7/8 and previous correction 8/8, teacher 8/8. This is retention testing on fresh seeds, not training replay. Across three distinct held-out protocols, each v0.3 candidate reached 40/40, v0.2 BC 37/40, previous correction 39/40, and rule teacher 40/40. These counts summarize small static simulator tests, not universal success probabilities.

[Retention receipts](../evidence/nav_v03_retention.json).

[Actual native replay](../assets/nav_v03_demo.mp4) demonstrates the BC candidate navigating three rotated obstacles in held-out layout3403, seed1801 (17.56 s to goal; matches paired evaluation). This is an illustrative replay, not an additional independent trial. [Replay receipt](../evidence/nav_v03_demo_receipt.json).
