# v63: fresh locked sensing results

|Regime|Arm|Reference valid|Reference MAE (mm)|Depth coverage|Recall|Unsafe false support|Unknown false support|
|---|---|---:|---:|---:|---:|---:|---:|
|Nominal|Original|99.88%|2.1|95.03%|63.53%|3/617|0/1018|
|Nominal|Reference|100%|1.3|95.03%|63.79%|3/617|1/1018|
|Nominal|Third view|99.88%|2.1|99.10%|64.97%|2/617|0/1018|
|Nominal|Both|100%|1.3|99.10%|64.84%|2/617|0/1018|
|Stress|Original|94.63%|6.9|91.16%|42.12%|4/599|6/1027|
|Stress|Reference|100%|4.3|91.16%|46.25%|6/599|6/1027|
|Stress|Third view|94.63%|6.9|97.77%|33.72%|2/599|1/1027|
|Stress|Both|100%|4.3|97.77%|33.46%|2/599|1/1027|
|Extreme|Original|83.75%|11.8|86.94%|15.36%|2/606|1/1006|
|Extreme|Reference|99.13%|7.2|86.94%|16.24%|7/606|4/1006|
|Extreme|Third view|83.75%|11.8|95.62%|13.58%|1/606|0/1006|
|Extreme|Both|99.13%|7.2|95.62%|11.42%|5/606|0/1006|

Reference redundancy measurably improves reference validity and MAE,
and improves recall in all three locked regimes, but increases
worst-scene unsafe false-support (stress 3.80%, extreme 3.12%);
baseline has stress unknown false-support 3.20% in one scene.
Additional coverage is not equivalent to correct support:
the third view's conservative hazard union reduces stress recall
8.40pp. All candidates fail predeclared calibration/test eligibility;
**no model or sensing intervention promoted**. No physical load
support, hardware safety, training, or locomotion claims.

For reproduction:
```bash
python -m training_public.support_redundant_sensor_v61 --raw /tmp/native_v61 --out /tmp/sensor_v61 --workers 6
python -m unittest tests.test_support_redundant_sensor_v61 -v
```
Each group's hashed evidence contains all labels, measured reference
estimates/error audit, gate statistics, probabilities, ray counts,
and first eight full feature rows per scene for regression tests.
Full feature hashes and native seed receipts allow regeneration
without committing duplicate full raw sensor caches. Every test metric
is computed from the exact archived probabilities and gate inputs.
No tuning using these locked test scenes. After three perception
batches, park classifier modifications and move to a different
bottleneck, closed-loop navigation generalization.
