# v0.14 — fixed full-duration disturbance onset support (experimental)

## Protocol differs from earlier versions
This experiment captures the actual native MuJoCo state + previous gait action at the end of a seeded walking history, immediately before a lateral physical perturbation. Each arm replays *the same* full planned 9–13 controls of lateral force (180–280 N) and roll torque (45–75 Nm), i.e. the same signed impulse, even if a fall occurs early. v07–v13 instead stopped the pulse at the fall trigger. This protocol is intentionally more demanding; its 4.8 s displacement origin is the original pre-push position, not v13's trigger position or v06's settled position. No comparison of the absolute success rate across those protocols is meaningful.

The delayed arm continues native walking until measured fall (upright <0.45 or height <0.17m), then applies 140ms zero motor torque and resumes the frozen v06 get-up policy. The immediate arm begins the prior at that fall. Candidate detection uses measured body lateral speed (>0.45 m/s) or roll rate (>1.8 rad/s); no disturbance sign, magnitude, seed, future label or scene ID enters the learned selector. The detector is evaluated from the known pre-push branch start; no real continuous pre-push false-alarm rate is claimed. State-conditioned modes include early frozen prior, stand PD, foot preparation plus contact Jacobian actuator torque, and measured lateral-velocity compensation using the native gait policy. Early responses last 18 controls, then use frozen recovery after a fall or standing. Foot preparation targets world-down and measured velocity via the actual foot Jacobian; all native joint/actuator ranges enforced. No body wrench other than the identical scheduled disturbance; no resets, artificial pose, kinematic teleport or externally injected braking. Native physics measured peak every 2ms, no stopping at displacement violation.

## Numerical audit and eligibility
The v13 test outlier seed 130971 +Y was exactly replayed from captured trigger with passive actuation, matching the original settled full integration array. At substep 62 (124ms), total contact normal force 654,712.425 N, foot normal sum 651,207.073 N, largest individual contact FR–terrain_0 327,540.882 N at signed distance −0.0228189 m (22.8mm penetration). All MuJoCo warning counters were zero. This severe numerical contact artifact is not a plausible hardware load. The audit reports every substep.

For v14, predeclared numerical validity requires finite state/contact forces, no new MuJoCo warnings and total normal contact force ≤10,000N at every 2ms step. This is a broad simulator sanity threshold, not a robot force rating or proof of contact accuracy. All arms must also complete the fixed perturbation impulse. Learning labels require every branch to be valid; heldout *common eligibility* requires every compared arm valid and full impulse. All attempted counts and raw per-arm trials remain, with invalid outcomes counted as failures in all-attempt summaries. No result is discarded from the raw evidence. Strict success requires full 4.8s, >=1s continuous stance stability including distance <.65m, and pathwise peak <=.65m.

## Actual training
24 fresh training attempts, six native branch trajectories each: 144 outcomes, 34,560 20ms controls / 345,600 native 2ms substeps. Every branch completed the prescribed push. 20 common numerical-valid state-action labels, counts [11 delayed, 0 immediate, 0 early prior, 1 early stand, 0 early prepare+brake, 8 early gait compensation]. A random-init 56D → 32 → 6 classifier fit by 450 AdamW updates (150 epochs ×3 minibatches). Label ordering: numerical validity/completed impulse then strict success, terminal success, lower measured peak and upright. No earlier heldout data were used for training. On train, all six modes failed strict and terminal gates in every case; every branch fell. Mean peak delayed 2.698m, immediate 3.476m, early gait compensation 2.963m. The learned choice is a diagnostic of minimization among imperfect modes, not a trained successful recovery policy.

## Reproduction and assets
From root with pinned native assets and training dependencies:

```bash
python -m training_public.terrain_disturbance_onset_v14 audit --data /tmp/onset_data --output /tmp/onset_audit.json
python -m training_public.terrain_disturbance_onset_v14 generate --data /tmp/onset_data --output /tmp/onset_out
python -m training_public.terrain_disturbance_onset_v14 train --data /tmp/onset_data --output /tmp/onset_out
python -m training_public.terrain_disturbance_onset_v14 test --data /tmp/onset_data --output /tmp/onset_out
python -m unittest discover -s tests -p test_terrain_disturbance_onset_v14.py -v
```

The compact `evidence/disturbance_onset_v14_data` can directly serve as the data directory for train/test. It retains every attempted pre-push integration state, prior gait action, original history hash, force/roll/seed recipe and manifest hashes. Model weights are numeric NPZ only (safe loader, no pickle), labels contain actual generated observations and actions. All branch and heldout reports, including failure traces/metrics and learning curve, are gzip JSON. No third-party raw model tensors are distributed.

## Frozen heldout results (no promotion)

| Split / metric | Delayed | Immediate | Learned |
|---|---:|---:|---:|
| validation attempted | 16 | 16 | 16 |
| validation individual numerical valid | 15 | 15 | 14 |
| validation common eligible | 13 | 13 | 13 |
| validation strict / terminal | 0 / 0 | 0 / 0 | 0 / 0 |
| validation common mean peak (m) | 2.826 | 4.150 | 2.857 |
| validation all-attempt raw mean peak (m) | 2.786 | 3.852 | 2.586 |
| test attempted | 24 | 24 | 24 |
| test individual numerical valid | 24 | 24 | 23 |
| test common eligible | 23 | 23 | 23 |
| test strict / terminal | 0 / 0 | 0 / 0 | 0 / 0 |
| test common mean peak (m) | 3.448 | 4.238 | 3.565 |
| test all-attempt raw mean peak (m) | 3.519 | 4.279 | 3.519 |

Every heldout branch completed the identical fixed pulse, every case fell, every shared eligible case crossed the cap and strict/terminal success remains zero both for common-eligible and all-attempt denominator. Validation failed total/per-direction/terrain gate. Test did too. In validation all-attempt mean appears improved but the common numerically-valid comparison reverses this conclusion. In test common-valid negative-Y peak 3.321→3.282 m while positive-Y regressed 3.565→3.825 m. The learned controller selected early compensation gait in 8/16 validation, and 11/24 test plus early stand in 1/24; the rest selected delayed. Those responses began before the observed fall. Mean detector time 40ms validation /36.7ms test, mean candidate fall time 116.3/121.7ms. None prevented fall. Final posture-only snapshot (upright >.94, height .24–.43 m, speed <.18 m/s, angular speed <.4 rad/s, ≥3 loaded feet, *ignoring position and dwell*) was 23/23 common-valid test for learned and 22/23 delayed, not a success metric.

Validation exclusions: delayed 140943 +Y 653,368N, immediate 140945 −Y 670,431N, learned 140943 −Y 652,265N and 140945 −Y 652,860N (3 distinct shared cases); test learned 140965 −Y 91,821N (1 distinct case). All warning counters were zero. The included numeric threshold addresses warning-silent force artifacts but cannot establish model generalization or realism.

**No model promotion or safety claim.** This is a failed pre-trigger stabilization experiment under the full stronger disturbance. Earlier detection alone and discretely selected stance/gait modes were not enough. A next phase needs more effective continuous whole-body balance actions and a disturbance severity curriculum with independently heldout full-force cases; numerical contact artifacts also warrant a separate grounded model/solver sensitivity study, not hiding cases by a tuned exclusion.
