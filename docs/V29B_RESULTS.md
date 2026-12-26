# v0.29b — fixed reference/direct blend diagnostic

Separate, predeclared before main v29 heldout results, executed because direct v29 strict completion remained zero. This is **not a separately trained residual model**. Native action-space interpolation each 20ms: (1−α) frozen rough reference action + α v29 progress-aware trained actor action, actual simulated state/command feedback for both. Same v23 Controller first-gap objective, native obstacle/body-envelope/fall/force/numerical checks, actual normal-reset and physical onset; no synthetic pose, reset or injected force after time zero. Frozen reference α0, historical direct v26b, v29 direct, and selected fixed blend evaluated on identical seeds. No additional optimizer updates/weights. Using reference at inference is explicit.

Independent train-only selection seeds291700–291707 (4 flat/4 original), compare α=.15/.35 and comparators, choose strict success count, then lower risk, original progress, overall progress. α=.15 locked before any validation/test: strict3/8 (all flat) and 1 risk vs α=.35 strict2/8 and1 risk. Frozen reference also3/8 strict,1 risk; initial v26b0/8,2 risk and v29 direct0/8,1 risk. Original strict0/4 all; no route claim.

Independent validation291940–291951, twelve attempts all ready; all four strict0/12. Selected blend 12 timeouts, zero risk vs reference2/12, v26b2/12, progress-direct4/12. Actual original progress .470m and49 physical step pairs, vs reference .317m/24 pairs, v26b .224m/38, progress direct .239m/47. Flat progress .573m/39 pairs. This is safer local movement but not strict task success. All timeouts counted as failures.

## Reproduce
```bash
python -m training_public.terrain_reference_blend_v29b --model models/terrain_progress_progress_aware_v29.npz --output /tmp/v29b
python -m unittest discover -s tests -p test_terrain_reference_blend_v29b.py -v
```
Evidence `evidence/reference_blend_v29b/{train,validation,test}.json.xz`, `selected.json` fixed alpha and gates. Full per-attempt native receipts and sampled trace hashes retained; no new training labels or weights. Same-machine repeat and fixed archive physical tolerances required. No hardware use or default policy promotion.

## Independent final test
16 new attempted/ready each (8 flat/8 original), strict0/16 all four arms.

| Arm | Risk /16 | Timeout /16 | Mean progress m | Actual physical step pairs |
|---|---:|---:|---:|---:|
| Frozen reference |2|14|.567|118|
| Historical v26b direct |3|13|.299|79|
| v29 progress direct |8|8|.400|141|
| Locked α=.15 blend |1|15|.564|121|

Selected blend flat .573m/47 pairs,0 risk; original .555m/74 pairs,1 clearance-exit risk. Frozen reference original .553m/71 pairs,2 risks; historical direct .301m/60 pairs,3 risks; progress direct .325m/76 pairs,7 risks. Thus the fixed blend maintains reference-like progress and reduces observed risk by one in the heldout sample, and is substantially less risky than progress direct; extended movement is not success. All 15 nonrisk blend runs timeout, original obstacle objective not completed. Zero strict successes on both independent validation/test; both promotion gates false. No claim of policy learning beyond existing v29 direct actor, no further tuning.
