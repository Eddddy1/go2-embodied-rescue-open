# v0.16 — isolate the loaded-stance single-foot step

Following v0.15's measured all-feet-loaded stagnation, original rubble terrain with a pre-time-zero generated, penetration-corrected stance is allowed to settle under native physics. This is an isolated supported-start skill, not normal-start route performance. No pose assignment during the live task.

## Native phase-classifier experiment

36 distinct train attempts, 25 genuine accepted support onsets (12 flat, 12 low strip, 1 original third-strip positive-demand stagnation). Eight native leg/phase profile branches per onset, 200 actual branch rollouts, 176,000 native 2ms physics substeps, 25 labels, 1,000 AdamW updates. 96D measured-state actor selects a leg and lift/reach/lower/recontact profile around frozen gait; three support foot targets anchored through local DLS. Training branches and selected live teacher all fail strict step completion. No claim of a successfully trained stepping policy.

Fresh matched validation: 2/10 accepted onsets, strict 0/10 all arms. Fresh matched test: 2/14 accepted onsets, 0/14 all arms. One validation step unloads and lifts 31mm but reaches only 7mm forward, below .045m criterion. Test learned no successful unload. No promotion. [Full native phase protocol](TERRAIN_SUPPORTED_STEP_V16.md) and [model card](MODEL_CARD_TERRAIN_SUPPORTED_STEP_V16.md).

## Separate physical weight-transfer diagnostic

48 fresh actual runs (12 dev, 16 val, 20 test). Explicit stance-weight transfer via bounded joint targets, not injected body force. Original third-strip native settled state (different from positive-demand stagnation). Validation accepted5/8, test4/10, same across arms. Conditional validation foot lift .01759→.05161m, unload0→3/5; test .00237→.03154m, unload0→1/4, best lift .09839m. No forward reach/recontact success; test adds one body boundary exit. Strict all-attempt completion remains 0/10 both. Both gates fail. [Full supplemental results](TERRAIN_SUPPORT_TRANSFER_V16.md).

The experiments expose a specific bottleneck: unloading can be induced by explicit support transfer, but stable forward foot placement and recontact are unsolved. Model is retained for diagnostic use only, original default and main unchanged.
