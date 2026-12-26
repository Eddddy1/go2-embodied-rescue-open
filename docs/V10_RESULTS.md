# v0.10 — swept body envelope, original obstacle geometry, early recovery

Experimental branch, simulation only; **no default controller promotion or hardware safety claim**. This branch extends the v0.9 experimental record, not the v0.8 default main branch. Complete raw receipts, numerical candidates and reproducible commands are linked below.

## 1. Learned body-envelope prediction
A new 58D MLP estimates the two lateral extents of the 23 collision-enabled robot geoms over 0.4 s. Native transformed conservative AABBs are sampled every 2 ms. 120 simulator episodes, 836 complete prediction windows and 197,200 native physics substeps (including warmup), 1,200 supervised updates on 224 train windows. Use separate validation-only residual margins. On 24 held-out nominal episodes (168 windows, 3,024 directed clearance queries), the learned calibrated model accepts **2,477 safe queries vs 1,982** for calibrated kinematics (+25.0%); neither accepts any of the 86 unsafe queries. It reduces mean excess from .1687 to .0961 m. Static calibrated accepts 4 unsafe queries. In a disjoint larger-command pressure cohort, unsafe admitted 6/230 vs kinematic 1/230; a subsequently declared hard support-domain abstention screen reduces unsafe admissions from 3/200 to 1/200 on a third independent shifted cohort while rejecting 66/166 windows. Still fails zero-unsafe shift gate; no safety or closed-loop promotion.

[Complete model card and reproducible commands](TERRAIN_ENVELOPE_V10_MODEL_CARD.md) · [actual evaluation figure](../evidence/terrain_envelope_v10.svg) · [numeric weights](../models/terrain_envelope_v10.npz) · [data](../datasets/envelope_v10).

## 2. Physical obstacles and continuous original route
Original physical geometry unchanged (no easier course substituted), two development speeds, fresh independent validation and test, physical obstacle contact checked at 2ms intervals. The corrected map/range planners use measured standing footprint, inflated obstacle geometry, bounded center corridor, finite path target, yaw slowdown and lateral position/velocity feedback. Both use ideal simulated state/odometry. 64 actual native runs plus 12 independent no-push ablation runs.

| Fresh test arm | Complete | Falls | Recovered | Obstacle contacts | Exits |
|---|---:|---:|---:|---:|---:|
| v09 known-map | 0/6 | 4 | 2 | 5 | 1 |
| v10 known-map | 0/6 | 5 | 3 | 0 | 4 |
| v09 range-map | 2/6 | 5 | 3 | 3 | 0 |
| v10 range-map | 0/6 | 4 | 1 | 2 | 3 |

The original footprint-mask geometry has a nominal path, but actual trajectories do not reliably follow it. In a fresh **no-push** comparison, both known-map arms 0/6 complete, old contacts4/exits2, new contacts0/exits4/stalls2. All applied push counts zero. Thus the gait/path tracking bottleneck exists even without fall perturbation; fallen state recovery is not the sole cause. Neither planner passes validation/test gates; no successful v10 route replay exists.

[Original-geometry protocol and results](TERRAIN_OBSTACLE_ROUTE_V10.md) · [no-push ablation](TERRAIN_OBSTACLE_NOPUSH_V10.md).

## 3. Early recovery
Two-window 14-parameter feedback search around frozen v06 on 20 archived **training-only** states (12 negative, 8 positive). Gravity/gyro and body-frame displacement feedback. Two separate train-only search objectives (56 total candidates, **242,212 actual control updates, 2,422,120 native 2ms physics substeps**); full horizon except common emergency limit, measured pathwise peak at 2ms. Four fresh generated state groups, 80 attempts, 78 eligible. Both searches fail independent strict peak-plus-terminal recovery gates; v06 unchanged.

| Search cohort | Candidate peak validation | v06 peak validation | Candidate peak test | v06 peak test | v08 terminal test |
|---|---:|---:|---:|---:|---:|
| Primary | 8/16 | 8/16 | 11/23 | 11/23 | 19/23 |
| Peak-priority | 7/15 | 8/15 | 12/24 | 12/24 | 20/24 |

The second candidate reduces negative-direction mean peak .9681→.9323 m on fresh test but all 12 negative cases exceed .65 m. In a frozen chronology diagnostic on the 12 primary negative cases, median first upright improves .389→.255 s; peak-cap crossing .309→.301 s. The issue changes from crossing the cap before upright in 10/12 to 2/12, yet peak success stays 0/12: lateral inertia after roll/stand remains. Neither objective meets the predeclared risk gates. All frozen nonzero candidate test receipts exactly replay after correcting the zero-controller floating blend.

[Recovery model card](terrain_peak_phase_v10_model_card.md) · [chronology](../evidence/terrain_peak_phase_v10_chronology.json) · [exact replay receipt](../evidence/terrain_peak_v10_replay.json) · [four native state shards](../evidence/dynamic_fall_v10_data).

## Next technical priorities
1. First make the **undisturbed** geometric-obstacle route actually traverse known feasible bypasses. Calibrate heading rotation, forward/stop primitives, dynamic body envelope, and tracking error instead of increasing obstacle padding indiscriminately. Use held-out feasibility and route tests before reintroducing dynamic perturbations.
2. Introduce stance/contact-aware velocity braking during transition to standing in recovery; a faster upright threshold alone does not dissipate lateral momentum.
3. Expand envelope training coverage to shifted command ranges and post-recovery states, assess conservative risk under independent held-out shifts; the current predictor is not qualified for route deployment.
