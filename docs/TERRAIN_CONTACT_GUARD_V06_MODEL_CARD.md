# v0.6 measured-contact attenuation for combined v0.5 controller

A separate deterministic calibration study, not PPO. Combines v0.5 learned residual (unchanged frozen numeric checkpoint) with v0.5 decoupled heading/lateral guidance and the separately fetched external measured 235D reference. Measures current MuJoCo strip nonfoot normal load, loaded-foot tangential slip, upright cosine and cross-track displacement. Risk memory attacks immediately and decays gradually; it attenuates residual amplitude and optionally forward-speed command. No terrain mode labels or future information in the attenuation, but exact pose/rays remain simulated and ideal, not real sensors.

8 predeclared candidates × 9 native calibration cases = **72 actual calibration runs**. Top 3 by completion, falls, exits and progress; evaluate each on fresh 12-case validation against frozen 45D, measured 235D, and unguarded combination. Require strict completion improvement over both frozen and measured references and no per-family fall or exit regression against either; test must also pass. No parameters changed after seeing fresh test. The three validation candidates all failed. Best validation research candidate: threshold .5, minimum residual scale .15, no speed attenuation, memory release .12.

## Actual new independent paired test

| Arm (18 fresh cases) | Completion | Falls | Exits | Stalls | Irregular completion |
|---|---:|---:|---:|---:|---:|
| 45D frozen | 2/18 | 7 | 0 | 9 | 0/6 |
| 235D reference | 12/18 | 1 | 3 | 2 | 2/6 |
| Unmodified v0.5 combination | **16/18** | **0** | **0** | 2 | 5/6 |
| Guarded combination | **16/18** | 1 | 1 | **0** | **6/6** |

The unguarded combination does well on this fresh test, yet its validation 9/12 includes one fixed fall versus zero in the reference; it is not selected/promoted. Guarded test removes stalls but introduces a perturbed fall and fixed exit. Validation 10/12, 1 fall, no exits also fails. **Do not promote** either on the basis of this experiment. Contact-based attenuation alone is not sufficient. The same-seed six-arm learned study is separate; do not pool different cohorts.

All four guard parameters are stored in an original numeric NPZ, not a neural policy or external checkpoint. [Raw receipts](../evidence/terrain_contact_guard_v06.json) · [Config](../configs/terrain_contact_guard_v06.json) · [Checkpoint](../models/terrain_contact_guard_v06.npz).

```bash
python -m pip install -r requirements-residual.txt
python -m benchmark.fetch_assets
python -m training_public.terrain_contact_guard_v06 --output training_runs/contact_guard_v06
python -m training_public.terrain_contact_guard_v06 --checkpoint models/terrain_contact_guard_v06.npz --output training_runs/contact_guard_v06_replay
```

Native verification checks zero residual/no guard against the separate decoupled reference for exact physics, validates non-overlapping seeds, bounded scaling and numeric sanity. No hardware or safety certification.
