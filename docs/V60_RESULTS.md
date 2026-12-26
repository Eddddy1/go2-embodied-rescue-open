# v60: independently locked test

24 scenes, 2,400 frames / 7,200 labels; no test-aware tuning. Actual
predicted probabilities, class counts, per-scene errors, Wilson and
cluster-bootstrap intervals and trained weights are versioned.

|Regime|Model|Supported recall|Unsafe false support|Unknown false support|
|---|---|---:|---:|---:|
|Nominal|Frozen original|65.06%|2/602|2/1028|
|Nominal|Frozen recalibrated|52.47%|2/602|2/1028|
|Nominal|Fused residual|47.66%|1/602|2/1028|
|Nominal|Uncertainty residual|48.96%|2/602|2/1028|
|Stress|Frozen original|40.90%|2/626|2/1043|
|Stress|Frozen recalibrated|33.38%|3/626|1/1043|
|Stress|Fused residual|29.82%|3/626|1/1043|
|Stress|Uncertainty residual|29.69%|3/626|2/1043|
|Extreme|Frozen original|14.96%|5/595|3/1063|
|Extreme|Frozen recalibrated|18.46%|6/595|16/1063|
|Extreme|Fused residual|16.98%|6/595|17/1063|
|Extreme|Uncertainty residual|15.63%|6/595|14/1063|

All candidates fail preservation of nominal and stress recall, and all
three fail the extreme per-scene unknown false-support gate (worst
3.03%, 3.03%, 2.94% respectively); fused residual also fails pooled
extreme unknown Wilson upper (2.55%). Frozen original passes strict
risk bounds on this cohort. Residual transfer avoids near-total recall
collapse of v57 on a different cohort, but **does not outperform the
competent frozen model**. Recalibration alone accounts for the larger
extreme recall gain, at cost of losing measured geometry gate and unknown
errors. No promotion. Do not fit again to these locked scenes.

Next research decision: stop repeated scalar confidence/feature adapter
experiments and test a physically meaningful sensing change. Candidate
uses independent redundant reference estimation or active additional
view with a fixed abstention policy; measure reference error and coverage
on fresh scenes separately from semantic corridor classification.
The current static ray experiments do not validate robot dynamics.

```bash
python -m training_public.support_residual_v58 --raw /tmp/native_v58 --out /tmp/residual_v58 --workers 6
python -m unittest tests.test_support_residual_v58 -v
```
