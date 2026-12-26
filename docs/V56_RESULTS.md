# v56: matched fused versus disagreement-aware support training

Train two MLPs (64/32 hidden, same seeds, sample order, class weights,
35 epochs, 1,295 gradient updates each) from scratch on the same 6,000
training corridor labels. New models have 151 and 166 measured features,
respectively. Final train weighted CE 0.0558 and 0.0458, not a hardware
success proxy. Saved NPZ weights contain numeric tensors only; separate
calibration selects gate/threshold from the same predeclared v0.3 grid
under pooled empirical + Wilson upper ≤2.5% and each calibration scene
empirical ≤2.5% for unsafe and unknown false support. No test data used.

| Model | Threshold | Nominal cal recall | Stress cal recall | Stress unsafe/unknown false support |
|---|---:|---:|---:|---:|
|Fresh fused|.9999|0.00%|5.03%|0.00% / 0.00%|
|Fresh disagreement|.999|2.02%|16.67%|0.50% / 0.19%|

The strict selection chooses extremely conservative confidence-only gates.
The extra features improve recall over the equally budgeted freshly fitted
fused model, but both have severe calibration coverage collapse. Lower
thresholds are not adopted after looking at test data. Frozen v0.3 dual
was trained on a different/larger original dataset; comparison tests
operational usefulness, not the causal effect of feature augmentation
versus a matched pretraining budget. No default promotion.
