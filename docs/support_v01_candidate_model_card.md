# Follow-up candidate (not the recommended baseline gate)

After examining the v0.1 baseline, we trained three original SupportPerception candidates from scratch on the same 1,440 training snapshots (horizontal reflection augmentation of the image/rays/corridor labels; camera gain/bias), calibrated only on the separate 576 calibration frames, then evaluated the selected candidate on **four brand-new scene seeds 410–413** (576 frames). No previous test frames were used in model fitting or selection. This is a new held-out layout set, and reported metrics should not be treated as a paired comparison with the original test.

| Run | Unsafe CE weight | Unknown CE weight | Cal supported recall | Cal unsafe false-support | Cal unknown false-support |
|---|---:|---:|---:|---:|---:|
| 43 | 1.35 | 1.25 | 35/608 (5.76%) | 8/552 (1.45%) | 0/568 |
| 44 | 2.5 | 1.8 | 14/608 (2.30%) | 6/552 (1.09%) | 0/568 |
| 45 (selected) | 4.0 | 2.0 | 65/608 (10.69%) | 13/552 (2.36%) | 0/568 |

The selection rule maximizes calibration supported recall under both calibration false-supported constraints ≤2.5%. All candidates ran 100 epochs. The selected threshold was **0.9875**. Fresh held-out outcomes: unsafe falsely supported **17/507 (3.35%)**, unknown falsely supported **0/602**, supported recall **81/619 (13.09%)**, supported precision **81/98 (82.65%)**, and overall accuracy **62.09%**.

The candidate exceeded the 2.5% safety target on the fresh test, and recall remains inadequate. It is an experimental diagnostic checkpoint, **not a replacement or deployment-ready model**. Both the released baseline and this follow-up expose the failure/abstention tradeoff instead of claiming the problem solved. The RGB/ray information and sampled scene diversity remain insufficient for robust support inference; next experiments should change sensing and task representation instead of merely increasing epochs or class weights.

Reproduce with the original generated train/calibration data:
```bash
MUJOCO_GL=egl python -m training_public.support_v01_candidate generate --data training_runs/support_v01_data --fresh training_runs/support_v01_fresh --output training_runs/support_v01_candidate --cache .asset_cache
python -m training_public.support_v01_candidate fit --data training_runs/support_v01_data --fresh training_runs/support_v01_fresh --output training_runs/support_v01_candidate
python -m training_public.support_v01_candidate test --data training_runs/support_v01_data --fresh training_runs/support_v01_fresh --output training_runs/support_v01_candidate
```

The selected checkpoint is numeric, no-pickle NPZ, with SHA256 and all measured calibration/fresh-test outcomes in `evidence/support_v01_candidate_results.json`. Load with the same `support_v01_inference` helper; never use this checkpoint as a stand-alone safety or locomotion controller.
