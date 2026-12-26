# v0.8 learned high-level navigation adaptation to measured terrain gait

The v0.7 navigation bridge showed that swapping a frozen 45D gait underneath the trained v0.3 GRU for the 235D terrain reference changes closed-loop behavior. This experiment explicitly collects native teacher trajectories using the terrain reference and the **unchanged v0.7 deterministic velocity feedback**. Both old and new student high-level actors and contextual heuristic teacher use that exact gait/feedback at evaluation. The 150-dimensional recurrent observation and learned direct body command interface are preserved: horizontal range rays, goal-aligned range transform, integrated simulated linear/angular odometry, previous high-level command. No global map or rule steering in student runtime. Native scene groups separate tall obstacles and low terrain for the two simulated range sensors; not learned segmentation or physical sensor validation.

Two predeclared upright launch distributions: nominal and off-center rotated position / yaw (position .12–.30m longitudinal, ±.25–.48m lateral and ±.65–1.25 rad heading before bounded random perturbation). These are **synthetic upright launch proxies for re-acquiring the goal**, not actual dynamic recovered states. Actual continuous recovery/replanning has its own v0.8 experiment. Train, aggregation, validation and test use disjoint layout seeds.

## Actual native data / updates

- 24 native teacher train rollouts, 17 reach/4 falls/3 obstacle contacts. 2,531 labels at 10 Hz.
- 16 native teacher validation rollouts, 15 reach/1 fall. 1,852 held-out labels used only for offline model selection.
- 16 actual aggregation rollouts using BC student mixed with teacher, 13 reach/3 falls, 1,802 additional labels (teacher labels on these visited states). Label histories and geometry receipt for each.
- Warm-start original v0.3 DAgger student; recurrent window training replays older **training** trajectories (never previous validation/test). Native BC 1,000 optimizer updates, mixed-label DAgger continuation 600. All 4,333 new fit labels retained, including failed teacher/learner trajectories. Numeric trajectory shards and original hashes available.
- Checkpoints chosen by offline validation command error within BC and DAgger fits. Native validation gate strictly requires aggregate completion gain and no family-specific fall/contact/bounds regression compared with the unchanged old GRU. Neither qualifies, retain old.

## Measured results

| Same-backend high-level policy | Native validation /16 reached | Fresh test /24 reached | Falls test | Contacts test | Bounds exits test | Timeout test |
|---|---:|---:|---:|---:|---:|---:|
| v0.3 old GRU | **14** | 18 | 2 | 4 | 0 | 0 |
| v0.8 BC adaptation | 13 | **21** | **1** | **2** | 0 | 0 |
| v0.8 DAgger | 12 | 18 | 4 | 1 | 0 | 1 |
| heuristic teacher | 15 (collection) | 19 | 3 | 1 | 0 | 1 |

On the twelve shifted/rotated restart-proxy test launches, old GRU reaches 6/12, BC 9/12, DAgger 10/12, teacher 9/12. On nominal starts old and BC each reach 12/12, DAgger falls to 8/12 reach; the aggregate test favors BC. **Do not promote BC solely on test after validation failed.** The DAgger arm trades nominal performance for restart improvements and is not promoted. No test tuning. All paired XML correspond exactly. These results are same-backend and separate seeds, so do not pool with v0.7 bridge cohorts.

## Reproduce

```bash
python -m pip install -r requirements-residual.txt
python -m benchmark.fetch_assets
python -m training_public.nav_terrain_train_v08 --output training_runs/nav_terrain_v08
```

[Full native receipts and training curves](../evidence/nav_terrain_train_v08.json) · [BC weights](../models/nav_terrain_bc_v08.npz) · [DAgger weights](../models/nav_terrain_dagger_v08.npz). 14 exact native array shards in dataset directories `nav_terrain_v08_train`, `nav_terrain_v08_validation`, `nav_terrain_v08_aggregation` with per-shard hashes and source seed config. No external teacher tensors, no historical private data. No physical robot claim.
