# v0.10 independent no-push obstacle diagnostic

Testing whether injected dynamic fall/recovery is the only obstacle-course failure mechanism. Original tall-box collider layout and four physical terrain strips unchanged; v09 known-map and v10 corrected known-map use same fixed previously selected .36m/s correction, same three-waypoint protocol, same gait/recovery state machine, ideal odometry. Only commanded external disturbance waveform is zero and its duration zero. All 12 actual trial receipts verify zero push control updates. Fresh fixed 10801–10803 and irregular 10811–10813 paired seeds, disjoint from earlier development/validation/test. No tuning and no default promotion.

| Arm | Complete | Falls | Tall obstacle contacts | Exits | Stalls |
|---|---:|---:|---:|---:|---:|
| v09 known | 0/6 | 0 | 4 | 2 | 0 |
| v10 corrected known | 0/6 | 1 | 0 | 4 | 2 |

Collision elimination accompanied by additional lateral exits/stall, no completion even without perturbation. Nominal planning/gait dynamics remain unresolved; fault cannot be attributed solely to dynamic fall/recovery. No physically easier substitute geometry. No successful example video fabricated.

Reproduce: `python -m training_public.terrain_obstacle_nopush_v10 --reference-cache .asset_cache/rough_reference_v04 --output training_runs/terrain_obstacle_nopush_v10`.

All raw native cases: `evidence/terrain_obstacle_nopush_v10.json`. Receipt unit test verifies all cases pair and zero applied pulse steps.
