# World-screen v24 model card

**Checkpoint:** `models/terrain_world_screen_v24.npz`, numeric arrays only,
loaded with `allow_pickle=False`. SHA256
`a369915b9aafc57fd34dd5b2e81d1689f354b6705e4a1a790bcde518f5edee11`.
Architecture 82→128 SiLU→128 SiLU→64, residual 63D physical state and one
risk logit. Inputs: 63D measured qpos/qvel/body AABB/upright/foot contacts
and terrain proximity, 12D known absolute joint targets, 7D known layout/
perturbation parameters. Train-only normalization included. Original
project-trained dynamics/risk weights, no external gait weights redistributed.

**Training:** 40 native baseline/v18 courses (38 numerically eligible),
19,552 actual complete training controls, 19,438 overlapping four-control
windows (123 positive risk targets), 1,200 supervised gradient updates.
Four-control state unroll and risk BCE with up-to-eight-control native
hazard targets. No direct actor/policy BPTT; no v23 data included in this
checkpoint. Validation 20 course trajectories; test 40, disjoint seeds and
fixed/irregular parity in five domains.

**Intended use:** offline short-window ranking/screening of a *known*
native joint-target sequence for simulation research, in combination with
conservative geometry and subsequent exact native physics. Not autonomous
policy rollout, unknown-action forecast, planning certificate, calibrated
probability, hardware operation or replacement of MuJoCo.

**Locked results:** test top30% shortlist recall current geometry38/42,
world-only20/42, combined40/42 (two extra windows only, precision2.70%).
Overlapping/paired windows correlated; not independent failure events.
Held-out learned xy MAE worse than persistence at all horizons, e.g.
test 160ms .04916m versus .02447m. World-only test transfer poor.
Rank improvements do not prove route success or collision prevention.
Separate v22 native route adapter 0/20 test success, body exits15 vs13
baseline; no promotion.

**Limitations:** known action sequences, scarce unsafe windows, ideal
simulator observations and known condition factors, small number of
physical course seeds, rare numerical spikes excluded from model
training but retained as native receipts, uncalibrated risk logits,
limited short horizon and weak state prediction. Model does not grant
safety permissions; all actual native route safety and completion
criteria remain independent.

**Reproduce/reload:** see `docs/V24_RESULTS.md` and
`training_public/terrain_world_screen_pack_v24.py`.
100 observed native archives reconstructed and SHA checked; all 12 compressed parts and native/archive indexes re-packed byte-identically; exact
published validation/test ranking, prediction and course metrics verified
on checkpoint reload. Numeric archive paths and native risk labels are
documented there. No real-robot evidence.
