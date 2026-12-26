# v0.14 | Native two-gap continuation from supported first-gap stance

## Protocol

The v0.13 second-gap probe initialized at a pose intersecting the raised strip. Merely lifting the root removed the initial collision but did not establish useful support. Here both original v09 tall boxes and unmodified fixed/irregular rubble remain in the MuJoCo scene. Every arm starts at the normal randomized reset near x=0. The identical v13 analytic sideways prefix passes the first box and settles at x≥1.89m, with 15 consecutive stable control samples. If it fails, the attempt ends and is counted. The second phase begins from that actual physical state, with no state assignment, teleport, or reset. The two matched arms independently replay the same prefix, whose trace and state hashes match exactly. No pushes, ideal simulator odometry and known map, frozen third-party 235D gait.

The original second gap is narrower on the negative side (0.58m). Target x is 3.24m, allowing stable stop within 0.03m of target. Body AABB corridor ±0.8m and obstacle normal force >1N stop are checked at every 2ms physics substep; a fall also terminates. Stable stop requires 15 samples, speed <.12m/s, upright >.92 and |yaw|<.2rad. This is a two-box test, **not a full route/rescue mission, real-machine deployment or safety certificate**.

Development compares baseline .42m/s, fast .68m/s, .42m/s envelope tracking, and .68m/s envelope tracking. The latter two center the actual collision AABB relative to corridor, damp measured lateral velocity and yaw rate, and reduce speed with lateral error; no learned joint policy or new optimizer updates. The .42m/s envelope arm was selected by development-only ranking. No development candidate met the strict non-regression gate. Freeze the selection anyway for diagnostic validation and test; no test tuning. Cohorts are seed-disjoint (8/8/12) and separate from prior evaluations.

## Results

| Split | First pass (shared) | Baseline both | Envelope both | Contact base→env | Body exits base→env | Falls base→env |
|---|---:|---:|---:|---:|---:|---:|
| Dev | 3/8 | 0/8 | 2/8 | 1→0 | 3→4 | 0→0 |
| Val | 5/8 | 1/8 | 2/8 | 0→0 | 4→2 | 1→0 |
| Test | 9/12 | 0/12 | 3/12 | 1→2 | 8→3 | 0→0 |

Conditional on actual first passage, test both-gap completion rose 0/9→3/9, with fixed 1/6 and irregular 2/6 across all attempts. The 9 independent test handoffs have 2–4 load-bearing foot contacts (named foot geoms, force >1N) and mean minimum ground contact distance −0.01372m. These are simulation contact penetrations from natural motion, not the former time-zero interpenetration. The development and validation handoffs also had 3–4 contacts. This is evidence of a supported handoff, **not** a claim about physical support margins or contact-load accuracy.

All 72 full attempts consumed 426,877 native 2ms substeps (108,151 after first passage). Test selected success seeds: 14500 fixed, 14505 and 14511 irregular. Test mean final x 2.275→2.364m. Failure remains significant: 14502 struck second box (223.34N simulator contact at x2.601,y−.378); 14507 and 14509 exited the body envelope, three fixed terrain attempts stalled at x2.06–2.10, at the raised strip. One first-stage contact persists in both arms. All unsuccessful first stages remain in unconditional results. Development and test strict gates failed (new exit/contact respectively); validation passed. Do not promote. Native contact forces are diagnostics, not real loads.

## Reproduction

```bash
python -m training_public.terrain_supported_continuation_v14 --output training_runs/supported_v14 --workers 2
python -m training_public.terrain_supported_continuation_v14 --output training_runs/supported_v14 --pack
MUJOCO_GL=egl python -m training_public.terrain_supported_demo_v14 --receipts training_runs/supported_v14 --split test --arm envelope --seed 14505 --output training_runs/two_gap.mp4
python -m unittest discover -s tests -p test_terrain_supported_continuation_v14.py
```

The three XZ packed split receipts share identical prefix traces losslessly; each original pretty-printed JSON receipt is rebuilt and SHA256 checked by read_archive. See [summary](../evidence/terrain_supported_continuation_v14/summary.json) and [index](../evidence/terrain_supported_continuation_v14/index.json).
