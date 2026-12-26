# v25 structured native residual world model: model card

- Checkpoint `models/terrain_residual_world_v25.npz`, SHA256
  `e05b803118e09aea80ce6a6570c53901b9ddd1df2c61ca3e9dc99586749737b3`.
  Safe numeric arrays only (allow_pickle=False), 82→128→128→44
  SiLU model with train-fit effective PD prior, normalized measurements,
  bounded velocity/contact residual, explicit translation/joint integration,
  normalized quaternion and derived upright.
- Input 63D measured physical state, 12D known joint targets, 7D known
  physical domain/strip geometry. Output 63D next state and risk logit/
  sigmoid. Known future action sequence only, not actor outputs.
- Train only original v24 38 numeric-eligible courses (19,552 complete
  native controls, 19,438 overlapping four-control windows, 1400 gradient
  updates); no fresh heldout used for fitting or tuning.
- Fresh 20 actual normal-start course receipts and 172 paired physical
  +/- .04rad target perturbations from exact integration states.
  State gate passes: 8-step root xy MAE .003768m vs CV .005777m, v24
  .053129m; joint .033538 rad, orientation 1.5315 degrees. Strict paired
  response gate fails: 4-control loaded error .004419 vs v24 .004247rad,
  even though all tested signs correct and 3/4 predeclared bins improve.
- Limited 8-control horizon, contact/low-load labels not exact contact
  independence, correlated physical windows and paired course prefixes,
  ideal simulator state and known condition parameters, regression prior
  not true rigid-body mechanics. Risk logit not separately qualified.
- Intended for offline simulation diagnostics and known-action model
  comparison only; not a certified differentiable controller, action
  gradient surrogate, hardware/safety policy, or proof of actor BPTT
  improvement. No promotion; native execution is sole route authority.
- Exact archive reloaded and all fresh/response metrics reproduced;
  see `docs/V25_RESULTS.md`. No real-robot evidence.
