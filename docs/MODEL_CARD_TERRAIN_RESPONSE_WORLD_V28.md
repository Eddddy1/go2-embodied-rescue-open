# v28 contact/action-response residual world-model card

- Primary numeric head `models/terrain_response_world_v28.npz`, SHA256
  `5c8abfd081381d3d96d0dcaa5996bab17adfde8fff391800a8509ddb26133803`;
  matched state-only head `models/terrain_response_state_only_v28.npz`.
  Requires exact frozen v25 base (not redistributed external gait).
  Loader `training_public.terrain_response_world_v28.load_model`,
  returns state63/action12/condition7 predictor. Bounded physical velocity/
  contact correction, explicit observed load and target error,
  quaternion/position integration inherited. Risk logit inherited,
  not independently qualified.
- Actual training: v24 train-only windows and 240 complete new native
  paired +/- target probes (balanced measured loaded/low-load and
  baseline contact-transition/stable strata), 900 supervised updates
  each matched-sampling variant. No v25 fresh heldout used.
- Independent fresh test:20 actual native courses,240 actual paired
  probes, all 480 branches completed without guard stops. Response
  4/8 loaded MAE .004338/.007312rad vs v25 .006971/.012714; low-load
  .006287/.006413 vs .017605/.019106; signs100%. State gate fails
  only 8-control root xy .00431980 vs .00410001m (+5.36%, limit5%).
  Response and numeric gates pass, overall qualification false.
- Known-action model diagnostic only; not autonomous actor, reliable
  trajectory/gradient surrogate, hardware control, safety certificate
  or proof of BPTT policy gain. Actual contact changes in local bounded
  simulation probes and correlated windows are not independent trials.
  No default promotion. See `docs/V28_RESULTS.md`, exact native
  train/test arrays and summary.
