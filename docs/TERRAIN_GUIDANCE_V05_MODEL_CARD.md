# v0.5 decoupled heading and lateral command calibration

This is a deterministic command controller around the **unchanged pinned external 235D terrain-scan reference** described in [v0.4](ROUGH_REFERENCE_V04_MODEL_CARD.md), not an independently trained locomotion network. The imported ONNX is fetched and hash-verified, not redistributed. Source model attribution and cross-engine mapping limitations are unchanged. Uses ideal MuJoCo pose, velocity and measured simulated downward rays; no physical robot interface.

## Method and selection

The v0.4 common course follower steers heading toward lateral velocity correction while also commanding body lateral velocity, sometimes leading to corridor departures. Hypothesis: decouple yaw and lateral velocity, add world lateral-speed damping, bound offset correction, and smoothly reduce forward speed when approaching the corridor boundary.

- World lateral command: clipped negative cross-track proportional/integral plus lateral-velocity damping. Heading target is a weighted fraction of the desired world velocity angle rather than full coupling. Transform the velocity vector into body coordinates; yaw tracking separately; same output limits and start ramp as the common reference.
- The 12 parameter tuples were declared before calibration. 108 actual training/calibration runs (3 families × 3 seeds × 12); choose 3 by success, fewer falls, fewer exits, then mean progress. On 12 independent validation layouts per arm, require greater total success than both the frozen and measured references, no increase of falls or exits in **any** family relative to either. Choose the best qualifying candidate before opening the 18-case paired test. Report held-out regression explicitly and do not promote on any such regression.
- Selected parameters: cross gain 1.5, velocity damping .6, integral .25, yaw gain 1.8, cross limit .4 m/s, boundary speed reduction fraction .25, heading coupling .35. No actor weights or low-level controller gains change.

## Results (same seeds only within each split)

| Policy | Validation success / fall / exit | Test success / fall / exit | Test irregular success |
|---|---:|---:|---:|
| Original 45D frozen with v0.4 guidance | 3/12 / 4 / 0 | 6/18 / 3 / 0 | 2/6 |
| 235D measured terrain with v0.4 guidance | 8/12 / 2 / 2 | 12/18 / 0 / 3 | 2/6 |
| 235D measured terrain + v0.5 guidance | **11/12 / 0 / 0** | **14/18 / 1 / 0** | **4/6** |

| Test family | Frozen completed/fall/exit | Reference completed/fall/exit | Decoupled completed/fall/exit |
|---|---|---|---|
| fixed | 1/0/0 | 4/0/1 | 5/1/0 |
| perturbed | 3/2/0 | 6/0/0 | 5/0/0 |
| irregular | 2/1/0 | 2/0/2 | 4/0/0 |

Validation gate passed; untouched test **failed** against both comparison policies because one fixed-course fall was introduced. Although test exits fell from 3/18 to 0/18 against the 235D reference and completion from 12/18 to 14/18, the frozen actor remains default. The small cohort does not certify safety. This is a promising controlled comparison, not a full-stack result.

## Reproduce

```bash
python -m pip install -r requirements-residual.txt
python -m benchmark.fetch_assets
python -m training_public.terrain_guidance_v05 --output training_runs/guidance
python -m training_public.terrain_guidance_v05 --checkpoint models/terrain_guidance_v05.npz --output training_runs/guidance_replay
```

The numeric checkpoint contains only seven fitted command coefficients. [Full receipts](../evidence/terrain_guidance_v05.json), [predeclared config](../configs/terrain_guidance_v05.json), [checkpoint](../models/terrain_guidance_v05.npz). Source model remains the externally downloaded reference, not included.

Selected paired holdout **seed 5381**, irregular terrain, same scene and initial condition; v0.4 reference exits the corridor at 4.20 s; v0.5 guidance succeeds at 7.60 s. [Silent paired replay](../assets/terrain_guidance_v05_demo.mp4) and [exact replay receipt](../evidence/terrain_guidance_v05_replay.json). The shorter replay freezes when terminal; the longer one continues. This is an illustrative selection from already reported outcomes, not an extra test or aggregate success proof.
