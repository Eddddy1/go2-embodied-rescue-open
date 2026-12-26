# v0.20 — direct low-layer curriculum experiments (not promoted)

The isolated v19 single step is not a stable continuous gait. Two separate direct joint-target policies were trained, starting at easy flat terrain; progression into rough curriculum is gated by actual independent development outcomes. No pose manipulation during live motion, actual native physics, disjoint train/development/heldout, source and numeric model kept. Neither policy passed the flat advancement gate, so complex terrain remained untrained frozen generalization diagnostics.

## Direct phase oscillator + PPO

Structured diagonal phase foot trajectory and local offline IK target table, trained 12D corrections output absolute joint positions, not a frozen gait residual. 9,216 actual native PPO transitions, 39 completed training episodes. Flat dev analytic −.233m vs learned −.090m mean progress; both 0/6 strict success and no valid forward unload/recontact pairs. Stage0 gate fails. Locked all three domains 0 success every analytic and learned arm; original raised-strip test actual measured pairs21→63 but mean progress −.034→−.025m, new body exit0→1. The initial original train/eval only checked finite state and physical obstacle/body guards; a separate exact replay of 120 locked validation/test cases added every-2ms warning, nonfinite and 10,000N total normal numeric sanity: 277,112 audited steps, max 1018.90N, no warnings/invalid, all statuses/progress/pairs exactly matched. This does not retroactively audit training.

[Full oscillator report](TERRAIN_DIRECT_GAIT_V20.md) · [model card](MODEL_CARD_TERRAIN_DIRECT_GAIT_V20.md).

## Teacher-initialized direct actor + PPO

Teacher generates 20/20 successful native flat episodes and 2,803 measured observation/action labels; 1,800 AdamW behavior-cloning updates. All raw labels exactly regenerated and checked against original per-seed hashes. Student directly predicts absolute joint targets from measured 256D inputs; no frozen teacher inference during student actuation. 9,216 actual additional PPO transitions, 127 completed train episodes. Development-selected checkpoint (before heldout): BC→PPO progress .241→.473m, forward pairs35→43; both 6/6 falls, 0/6 success, so flat gate fails.

| Independent test terrain | Teacher | BC direct | PPO direct |
|---|---:|---:|---:|
| Flat | 12/12 | 0/12 | 0/12 |
| Low strip (untrained) | 3/12 | 0/12 | 0/12 |
| Original raised strip (untrained) | 0/12 | 0/12 | 0/12 |

Flat BC→PPO mean progress .196→.487m and actual forward unload/recontact pairs52→87, yet all 12 test episodes fall for either student. Heldout elevated-strip PPO risk11/12, teacher3/12. Actual new audit all 180 val/test arms, 230,259 native physics substeps, max total normal1621.19N, zero warnings/numeric invalid. These are native simulator values, not hardware loads.

[Full distillation report](TERRAIN_DIRECT_DISTILL_V20.md) · [model card](MODEL_CARD_TERRAIN_DIRECT_DISTILL_V20.md).

**Together:** 18,432 actual PPO transitions (two separate runs, each stopped at flat gate), 2,803 actual teacher labels, 1,800 supervised updates, 300 separately audited heldout arms / 507,371 physics substeps. No trained gait qualifies. More open-loop phase shaping or offline BC alone does not resolve stability under self-generated states; use verified native easy-step control and train on-policy corrective demonstrations/continuous balance, before escalating terrain. No default route or hardware safety claim.
