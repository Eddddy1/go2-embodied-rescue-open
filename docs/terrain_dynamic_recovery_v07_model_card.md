# v0.7 dynamic locomotion-fall recovery — measured bounded-recovery limitation

## Scope and provenance

Simulation-only recovery from **actual walking, physical external perturbation, and falling**, distinct from static v0.6 side-pose initialization. No private data, real robot, hardware command or resumed-route success is claimed. The external reference is the pinned public FR-Net **plain PPO companion** recovery actor, not the mass-contact prediction model; source and license/weight handling are those in the v0.6 cards. It was downloaded on demand and SHA/Git-verified, then extracted with torch.load(weights_only=True), native actor only. No external teacher tensors or original checkpoint distributed. The v0.7 candidates continue the project v0.6 BC student under new teacher action labels; not independent PPO, not a new independent random initialization.

## Actual state generation and matched replay

Each trial begins with normal upright native MuJoCo Go2 and frozen gait actor on a flat floor or the public low transverse-strip scene. The robot walks using forward commands randomized 0.45–0.70 m/s, with 75–114 policy steps before the perturbation. A force pulse is applied in world lateral Y ± direction: 180–280 N lateral, opposite-sign roll torque 45–75 N·m, planned 9–13 control steps at 20 ms (0.18–0.26 s); force terminates at fall detection (upright <.45 or height <.17 m over measured local ground). All actual 136 main attempts received a force pulse; actual impulse range on fresh test was 18.33–38.97 N·s. This deliberately induced failure protocol is **not a natural-fall incidence estimate**. Left/right below refers to signed perturbation direction (−Y/+Y), not necessarily the final robot underside orientation.

On the actual native simulator timeline the wrench and motor torques are cleared, then physics advances passively 7×20 ms. There is no reassignment of pose, velocity, joints or simulator time between walking, falling, settling and capture. Eligibility requires ≥.15 m displacement before settle and post-settle upright <.75 or local base height <.20 m (still fallen); other attempts remain in receipts. Full **mjSTATE_INTEGRATION** vectors at detection and post-settle are captured. Each matched evaluation clones that complete captured state through mj_setState and mj_forward, with an exact before/after integration-state assertion. This branching is necessary for shared initial conditions across recovery methods; there is no pose reinitialization or artificial relocation of the robot. The recovery controller history starts at zero previous action, consistent across arms. Ground height used in criterion is measured by static-geometry downward ray, not a policy feature.

The full dataset generator writes per-step complete integration state, gait action and applied wrench plus passive-settle state histories. For lightweight release all attempted trigger and post-settle vectors (eligible and noneligible) are bundled in numeric per-group NPZ under `evidence/dynamic_fall_v07_data`; full histories (approximately 8 MB for main groups) can be regenerated from fixed seeds. Manifest includes original full history file SHA, per-row integration, gait-history and trigger/settle hashes, force, impulse, direction, terrain, actual pre-walk displacement and initial posture. Compact manifests contain **separate** compact archive hashes. Individual state hashes verify on every evaluation. Compact-test replay of selected actor exactly matched all original per-trial receipts.

| Group | Seeds | Attempts | Eligible actual fallen states |
|---|---:|---:|---:|
| Train | 70700–70723 | 48 | 44 |
| DAgger | 70800–70811 | 24 | 22 |
| Validation | 70740–70751 | 24 | 23 |
| First test (frozen) | 70760–70779 | 40 | 39 |
| Separate mirrored diagnostic test | 70960–70979 | 40 | 40 |

Every seed has both force signs, parity alternates flat/strip. No test seed in training/validation, test generated after checkpoint selection. These are disjoint initial conditions on two fixed terrain families, not unseen complete terrain geometries. Full physical recovery horizon 4.4s, same source-PD 30/.8, curled-target action scale .25 and 45D recovery observations for all arms; native torque/joint bounds. Strict success requires final continuous ≥1s upright >.94, local height .24–.43m, speed <.18m/s, angular speed <.4rad/s, ≥3 loaded feet, and displacement <.65m from captured fall state. Timeout/displacement >1.5m terminal failure. No limit loosened after observations.

## Native teaching and validation selection

Train collection from 44 eligible actual dynamic fall states, frozen teacher strict success 21/44 (−Y 1/24, +Y 20/20). **9,511** teacher action labels includes both successful and failed teacher rollouts; retained explicitly, not successful-only data. Continue v0.6 BC weights with MSE, 35 epochs / 1,295 optimizer updates, learning rate .00015, loss .05005→.002983. Separate on-policy student collection DAgger 22 eligible, strict success10/22; teacher relabels observed student state/actions, **4,840** additional labels, 25 epochs / 1,400 updates on combined labels, terminal training loss .002150. Training JSON stores counts and SHA256 of original numerical observation/action arrays, complete raw receipts and loss curve; no teacher tensors/data bytes bundled. Candidate checkpoints `terrain_dynamic_bc_v07.npz` and `terrain_dynamic_dagger_v07.npz` are both preserved as unsuccessful continuation candidates.

Validation v06, BC continuation and DAgger each **11/23** strict successes (−Y0/12, +Y11/11). Tie retained original v06 model. `terrain_dynamic_recovery_v07.npz` contains exactly equal arrays to v06 BC — not a promoted newly trained model. Test described all candidates after freeze; no selection based on these results.

## Independent full gate results

| First fresh test | Success / eligible | −Y | +Y | Flat | Strip |
|---|---:|---:|---:|---:|---:|
| Same-PD direct stand | 5/39 | 2/20 | 3/19 | 4/20 | 1/19 |
| External frozen teacher | 18/39 | 0/20 | 18/19 | 10/20 | 8/19 |
| v06 BC student (retained) | 18/39 | 0/20 | 18/19 | 10/20 | 8/19 |
| v07 BC continuation | 18/39 | 0/20 | 18/19 | 10/20 | 8/19 |
| v07 DAgger continuation | 18/39 | 0/20 | 18/19 | 10/20 | 8/19 |

All learned methods finish upright >.94 in **38/39** eligible cases; all **20/20** −Y cases finish upright but exceed .65m allowed displacement. This is specifically **bounded recovery failure**, not an inability to stand. The original transfer is effective for many side-fall snapshots but remains inadequate for dynamically inverted/rolling states under the strict bounds. Teacher imitation of those failures did not solve displacement. Physics and policy observations are native static/rolling-state simulation only, no claim about real robot or cluttered rescue environments.

## Separate reflection diagnostic

Based on original validation asymmetry, predefine sagittal input/action reflection of frozen actor plus two gravity-sign conditional variants; select exclusively on the original validation set (not original test). Mirrored teacher achieves 13/23 (−Y4/12 vs0; +Y9/11 vs11), best aggregate but directional regression. Conditional v06 policies fail 0/23. Freeze mirrored teacher as **diagnostic only** and generate a brand-new 40-state test, all eligible.

| Separate fresh test | Overall | −Y | +Y | Flat | Strip |
|---|---:|---:|---:|---:|---:|
| v06 BC | 19/40 | 0/20 | 19/20 | 10/20 | 9/20 |
| External original teacher | 20/40 | 0/20 | 20/20 | 10/20 | 10/20 |
| External mirrored teacher | 23/40 | 6/20 | 17/20 | 10/20 | 13/20 |

Reflection improves aggregate but hurts +Y. All original teacher and v06 cases end upright, mirrored 39/40; 16 mirrored upright cases exceed displacement. No promotion, no claim of solved dynamic recovery. No external tensors distributed. Next work should optimize displacement under genuine varying inversion and momentum using a teacher or native reward that actually meets this criterion, rather than merely imitating more failed trajectories.

## Reproduce

```bash
python -m benchmark.fetch_assets
python -m training_public.terrain_getup_frnet_fetch_v06 --output /tmp/frnet_teacher.pt
python -m training_public.terrain_dynamic_fall_v07 generate_fit --data training_runs/fall_v07 --output training_runs/fall_v07_run
python -m training_public.terrain_dynamic_fall_v07 train --data training_runs/fall_v07 --output training_runs/fall_v07_run --checkpoint /tmp/frnet_teacher.pt --temporary-npz /tmp/frnet_actor.npz
python -m training_public.terrain_dynamic_fall_v07 generate_test --data training_runs/fall_v07 --output training_runs/fall_v07_run
python -m training_public.terrain_dynamic_fall_v07 test --data training_runs/fall_v07 --output training_runs/fall_v07_run --checkpoint /tmp/frnet_teacher.pt --temporary-npz /tmp/frnet_actor.npz
python -m training_public.terrain_dynamic_fall_compact_v07 replay --data evidence/dynamic_fall_v07_data --output training_runs/fall_v07_replay.json --groups test --checkpoint models/terrain_dynamic_recovery_v07.npz
python -m unittest discover -s tests -p test_terrain_dynamic_fall_v07.py
```

Reflection commands: `python -m training_public.terrain_dynamic_recovery_symmetry_v07 {select,generate_test,test}` in that order with `--data training_runs/fall_v07 --new-data training_runs/fall_v07_sym --output training_runs/fall_v07_sym_run --checkpoint /tmp/frnet_teacher.pt --temporary-npz /tmp/frnet_actor.npz`. Numeric model/state loading uses allow_pickle=False, strict schema, finite tensors; full state hashes verified. Tests 3/3, including an extra native physical-fall capture/replay and wrench clear (seed70901 separate from training/test). Project training code Apache-2.0; upstream teacher dependence BSD notice as v0.6. No hardware or real rescue validation.
