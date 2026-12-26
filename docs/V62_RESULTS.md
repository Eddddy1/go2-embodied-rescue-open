# v62: factorial diagnostic and frozen calibration

The measured geometry gate (.65 coverage, <2 positive / <4 negative
returns, valid reference) and .97 threshold are identical in all arms.
No optimization, no retraining. Diagnosis and calibration are separate
from locked test, extreme stress is absent from both.

In diagnostic stress, original→nine-ray reference-only valid fraction
95.25→100%, reference MAE 6.7→3.9 mm, and supported recall
37.75→38.59%; third view increases valid depth coverage
90.91→97.76% but lowers recall to 33.52%.
Calibration stress: original/reference/third/both recall
40.33/44.05/31.88/36.49%. In nominal calibration, all arms have
one unsafe class per-scene false-support rate 3.17%, above the 2.5%
gate, including unchanged baseline. Thus **no eligible calibration
candidate**; retain all predeclared arms for diagnostic-only test,
without adjusting thresholds or picking a winner after seeing results.
