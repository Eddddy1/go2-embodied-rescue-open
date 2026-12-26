# v57: locked support perception evaluation, including unseen stress shift

Fresh test scenes remain disjoint from fit/calibration. Three regimes ×
eight scenes ×100 static frames, 2,400 frames / 7,200 corridor labels.

| Regime | Model | Supported recall | Unsafe false-support | Unknown false-support |
|---|---|---:|---:|---:|
|Nominal|Frozen v0.3 dual|61.20%|3/604 (0.50%)|1/1046 (0.10%)|
|Nominal|Fresh fused|0.00%|0/604|0/1046|
|Nominal|Fresh disagreement|1.60%|0/604|0/1046|
|Stress|Frozen v0.3 dual|42.23%|5/581 (0.86%)|1/1028 (0.10%)|
|Stress|Fresh fused|3.54%|1/581 (0.17%)|0/1028|
|Stress|Fresh disagreement|15.30%|3/581 (0.52%)|2/1028 (0.19%)|
|Extreme|Frozen v0.3 dual|16.49%|1/560 (0.18%)|1/1076 (0.09%)|
|Extreme|Fresh fused|12.17%|0/560|4/1076 (0.37%)|
|Extreme|Fresh disagreement|24.87%|3/560 (0.54%)|11/1076 (1.02%)|

Extreme recall improves 16.49→24.87% against frozen (but unknown false
support increases 0.09→1.02%). Stress recall drops, and fresh disagreement
worst stress scene unsafe false support =3.17%, above 2.5% even though
pooled Wilson upper is 1.51%. Nominal coverage collapses. Thus the candidate
fails the unchanged per-scene risk/aggregate Wilson/recall gate and is NOT
promoted. Overall fresh frozen v0.3 already meets the strict test risk
constraints in this cohort, so retain it and accurately report poor
extreme recall instead of loosening risk.

Next: start from the already competent frozen model, append zero-init
uncertainty residual features or use a calibrated disagreement gate;
test preservation of nominal and stress coverage versus scratch on
a new independent cohort. Keep fresh training/calibration/test scene IDs
nonoverlapping. Do not tune thresholds on these locked test scenes.
This is a materially different hypothesis, not additional epochs only.

Reproduce with locked dependencies:
```bash
python -m training_public.support_view_uncertainty_v55 --raw /tmp/support_native_v55 --out /tmp/support_v55 --workers 6
python -m unittest tests.test_support_view_uncertainty_v55 -v
```
Versioned proof: raw generation receipts and hashed feature shards,
per-scene confusion, naive Wilson and scene cluster bootstrap intervals,
actual model weights and training curves in
`evidence/support_view_uncertainty_v55`.
