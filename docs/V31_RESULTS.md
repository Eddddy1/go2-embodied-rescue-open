# v0.31 — Joint state retention and measured action response

## Objective and decision

v28 improved measured paired-target response, but missed its predeclared 8-control xy state retention gate by 0.36 percentage points (+5.36% vs allowed +5%). v31 addresses that tradeoff without changing the frozen v25 structured dynamics, retuning old heldouts or loosening the gate. **Both new heads pass the new independent test's unchanged 5% state gate, stricter pair-response gate and native pair numerical/risk gate.** The predeclared joint head improves 8-step xy error by 7.96% against v25 and by 13.36% against v28 on this same fresh cohort. The qualified result is only offline known-action prediction and short-horizon physical action-response identification. No model-based actor update (BPTT), risk-screen replacement, route intervention or controller promotion was run.

## Method and actual training

Both heads use the same v28 warm start, fixed v25 structured physical base, derivative-compatible PD prior, velocity integration, ordered body AABB and nonnegative physical load channels. The root linear velocity correction cap is 25% of v28 (0.01375 m/s per component), while angular/joint/foot residual caps are retained. Both learn measured 8-control state dynamics and measured paired-action response; the primary `joint` adds an explicit xy endpoint objective (actual truth plus a frozen v25 rollout anchor) at horizons 1/4/8. `no_anchor` is a compute-matched controlled ablation excluding just that objective. The cap reduction is common to both, so the ablation isolates the added anchor term (not the individual contribution of cap reduction). No heldout candidate selection.

- Archived **v24 train**: 38 numeric-valid of 40 collected course episodes; 19,286 overlapping complete 8-control windows.
- Archived **v28 train**: 20 valid native course episodes; 11,641 overlapping complete 8-control windows and 240 complete measured paired perturbations (60 per initial load × unperturbed baseline contact-transition stratum). Reuse only train partition; no new training physics in v31.
- Each arm: 480 actual AdamW updates (960 total), lr .00015, random seed 3101; 24 v24 + 24 v28 native state windows, 24 complete pair draws (6 per stratum) per update. Same draws for both arms. Curves and exact weights in [summary.json](../evidence/joint_world_v31/summary.json).
- Measured state port: 63D; action: 12 absolute joint targets; 7D simulator condition. One control is .020 s (ten .002 s MuJoCo steps). 1/4/8-control horizons are .02/.08/.16 s.

## Fresh locked test collection

Two seeds in each of nominal (31200–31201), low-friction (31220–31221), mass-high (31240–31241), strip-high (31260–31261), combined (31280–31281), paired baseline and v18 frozen native courses. All seeds disjoint from original v24, v25 and v28 sources. Training stopped and both weight hashes frozen before collection.

20/20 native courses numerically valid, 100,775 actual physics substeps, 2,493 eligible overlapping state windows. Course outcomes are separately retained: 2 complete successes, 9 body exits, 3 contacts, 3 falls, 2 first-entry misses, one timeout. These frozen courses generated data, not outcomes of either learned world model.

240 actual paired carried-state branches: 120 initially loaded, 120 low load, 60 in each of four load × native baseline transition strata. The same measured integration state is restored exactly before +/-0.04 rad thigh target shift. Both sides retain real target clipping, torque limits and native contact checks. All **480/480 branches** completed eight controls (38,400 actual physics substeps), no numerical/contact/body-exit/fall stop. Peak aggregate normal force 1,545.19 N, 2,290 torque-saturation component events and 2,686 target-clipping component events; these are counts of components, not independent episodes. Requested target displacement is +/-0.04 rad, applied targets clipped against native joint limits. Every numeric branch retained; no dropping failed branches to improve metrics.

Total fresh collection: 139,175 physics substeps. State window labels and branch pairs are correlated within courses, not independent physical trials. These native branch guard outcomes are properties of fixed short perturbations, not outcomes of learned model intervention.

## State prediction on identical fresh windows

Mean absolute errors; xy in metres, joint in radians, orientation sign-invariant mean angle in degrees. Lower is better. Full precision in machine receipt.

| Model | xy h1 | xy h4 | xy h8 | joint h1 | joint h4 | joint h8 | orientation h1 | h4 | h8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Constant velocity | .00013925 | .00186342 | .00631516 | .00458786 | .04260622 | .12298047 | .115353 | 1.248397 | 3.304769 |
| v24 | .01117289 | .03064281 | .04957362 | .00773162 | .02551237 | .04243116 | .274428 | 1.002474 | 1.829793 |
| v25 | .00009790 | .00116097 | .00378504 | .00329433 | .01688315 | .03005130 | .087881 | .670877 | 1.431557 |
| v28 | .00009572 | .00118852 | .00402071 | .00336262 | .01721164 | .02960046 | .089131 | .677385 | 1.452306 |
| v31 no-anchor | .00009468 | .00114086 | .00382755 | .00336323 | .01722499 | .02961712 | .089397 | .677109 | 1.437568 |
| **v31 joint** | **.00009203** | **.00107467** | **.00348372** | .00336370 | .01725413 | .02964871 | .088945 | .675831 | 1.440104 |

The anchor improves root position at all horizons relative to no-anchor and improves xy relative to v25; it does not improve every state component. Some joint/orientation errors remain slightly higher than frozen v25 but inside the strict 5% threshold. Compared with v28, both v31 heads regain state retention; on this **new** cohort v28 still exceeds the 5% 8-step criterion. These are not a same-seed rerun of the old v28 test.

## Actual paired-action response

MAE of signed target-joint response (predicted plus-minus trajectory minus actual plus-minus trajectory), radians, 120 pairs per load group. Every horizon/load group is evaluated on the same actual pairs.

| Model | loaded h4 | loaded h8 | low-load h4 | low-load h8 |
|---|---:|---:|---:|---:|
| Constant velocity | .01455567 | .03150853 | .03518066 | .05107203 |
| v24 | .00771060 | .01607234 | .02338383 | .03077018 |
| v25 | .00699909 | .01272554 | .01931365 | .02230923 |
| v28 | .00426843 | .00678317 | .00643613 | .00836159 |
| v31 no-anchor | .00434449 | .00653846 | .00619451 | .00830236 |
| **v31 joint** | **.00434671** | **.00687813** | **.00628781** | **.00839020** |

Relative to v25, joint response error drops ~37.9%/46.0% in loaded h4/h8 and ~67.4%/62.4% in low-load h4/h8. Sign accuracy is 100% at h4 both and h8 loaded, 99.17% at h8 low-load (119/120), equivalent to v25/v28 on this cohort. The new primary does **not** dominate v28/no-anchor response in every bin: specifically loaded errors and low-load h8 are slightly worse than v28, while low-load h4 improves. The tradeoff restores the state gate, not universal state/response superiority.

### Contact-transition stratification (60 pairs per bin)

| Stratum / model | loaded h4 | loaded h8 | low-load h4 | low-load h8 |
|---|---:|---:|---:|---:|
| transition v25 | .00898666 | .01612233 | .01692032 | .01970859 |
| transition v28 | .00561097 | .00854499 | .00627500 | .00943668 |
| transition no-anchor | .00580502 | .00831898 | .00621935 | .00939668 |
| transition joint | .00576900 | .00871265 | .00615375 | .00953375 |
| stable v25 | .00501153 | .00932874 | .02170698 | .02490987 |
| stable v28 | .00292589 | .00502135 | .00659725 | .00728649 |
| stable no-anchor | .00288396 | .00475793 | .00616967 | .00720803 |
| stable joint | .00292442 | .00504362 | .00642186 | .00724665 |

The contact-transition status is measured on the unperturbed native baseline, not future label information supplied to the model. Both strata improve relative to v25; they are correlated subsets of the paired experiment.

## Predeclared qualification

| Gate | joint | no-anchor |
|---|---|---|
| Every 1/4/8-step xy, joint, orientation MAE ≤1.05× fresh v25 and ≤v24/CV | PASS | PASS |
| Every loaded/low-load h4/h8 joint-response MAE <both v24 and v25; sign accuracy ≥.65 | PASS | PASS |
| Native data numerical validity and no perturbation branch contact/exit/fall/numeric stop | PASS | PASS |
| Overall offline qualification | **PASS** | **PASS** |
| Route/default promotion | NO | NO |

No risk-classification quality gate was run. The inherited risk logit is not requalified by these metrics; subsequent policy optimization would require separate locked policy and safety evidence. No real robot testing.

## Reproduction and exact evidence

From repository root in the pinned training environment:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/go2-v31-mpl
python -m training_public.terrain_joint_world_v31 --phase fit --out /tmp/v31_joint_repro
# Weight hashes frozen in training.json; independently collect only afterward:
python -m training_public.terrain_joint_world_v31 --phase test --out /tmp/v31_joint_repro --workers 2
python -m training_public.terrain_response_world_pack_v28 \
  --source /tmp/v31_joint_repro/test --out /tmp/v31_joint_packed/test
cp /tmp/v31_joint_repro/test/pairs* /tmp/v31_joint_packed/test/
python -m unittest discover -s tests -p 'test_terrain_joint_world_v31.py' -v
```

The published `evidence/joint_world_v31/test/` stores complete native course and paired response numeric arrays in lossless XZ-packaged NPZ payloads. Existing v28 pack reader verifies each compressed part, raw part, episode/pair payload SHA and exact common paired initial measured state; native integration and action histories are retained per pair. All 20 course and 240 pair records were reloaded and state/response/stratum/gate values reproduced exactly from the archive and installed checkpoints. Each individual blob is <900 KB. In asserted exact archive replay, no physics is regenerated; it verifies the actual saved numeric trace and deterministic model inference.

Weights (SHA256):
- v25 frozen base: `e05b803118e09aea80ce6a6570c53901b9ddd1df2c61ca3e9dc99586749737b3`
- v28 warm-start head: `5c8abfd081381d3d96d0dcaa5996bab17adfde8fff391800a8509ddb26133803`
- v31 joint: `b1e87ff568cd2b556a1252d515a1529038b26be886cd831be43c76b87793117e`
- v31 no-anchor: `e664dd8207d0ecbb32b02e647e6613831e3c3db6154d61e1eecea32afa7a0039`

API: `terrain_joint_world_v31.load_model(path).predict(state[N,63], action[N,12], condition[N,7])` returns next-state array and inherited risk probability. No robot-control API or policy checkpoint is added here. See [model card](MODEL_CARD_TERRAIN_JOINT_WORLD_V31.md).
