# v20 separate teacher-initialized direct locomotion actor

After the initial phase-oscillator curriculum failed its flat-stage gate,
a separate experiment uses disjoint fresh seeds and actual native teacher
labels. The frozen 235D reference provides target labels only during BC
collection and teacher comparator; it is **not called** in learned inference.
Actor emits direct absolute joint targets `DEFAULT + action*[.55,.9,1.2]`
per leg, clipped to actual joint ranges; PD25/.5, original torque-speed
envelope. Previous action history reconstructed from commanded joint targets.
Measured state: 235D reference observation (including native terrain rays)
+ per-foot load, slip, clearance, phase sine/cosine, center error =256D.
Controller internally requests fixed .30m/s forward with measured lateral/yaw
feedback; not general destination-following. Direct actor has no external
gait output input. Native phase/contact reward and true unloaded-to-recontact
foot forward advances used in PPO, same reward and stage metrics as initial
direct oscillator experiment.

Every actual 2ms motor update checks finite ctrl/qpos/qvel/qacc, warning
counter increments, aggregate absolute normal force across actual MuJoCo
contacts ≤10000N, body y extent ±.8m and tall obstacle force ≤1N. Prefix
settlement is also audited. Numeric guard stops invalid trials.
Isolated pre-time-zero generated and penetration-corrected entry, no pose
assignment after task begins. Stage0 flat, stage1 original low strip, stage2
original third strip with seeded mass/friction variation and fixed/irregular
families. Difficulty advancement requires repeatable dev progress with
physical stepping and risk gate; no test tuning. All heldout attempts count.

BC actual native teacher: 20/20 flat successes, 2,803 state/action labels,
1,800 supervised AdamW updates, 128×128 tanh actor. No external policy tensor
redistributed. PPO 3 native workers, 512 controls/env rollout, 128 batch,
3 epochs, lr .00015, gamma .99, GAE .95, seed202021, BC-initialized policy
mean, log std −2.1. Final PPO stopped after 9,216 native transitions,
127 completed training episodes because flat development gate failed.
Development selection BC vs post-PPO by strict success, lower risk, actual
forward foot pairs, then net progress. Post-PPO selected: mean forward
progress .241→.473m, pairs35→43, both falls6/6 and strict success0/6.
The learned actor remains unqualified; harder domains are frozen
generalization tests only. Separate original oscillator actor retained.

API `DistilledController(e,actor=load_actor(path),center=lane)`, same
`start()` measurable >=3 support feet/upright/slow gate, `target()`
absolute q target, `observe()` once after actual 50Hz physics. Host
must maintain same physical guards. No pose assignment in live API.

Selected checkpoint `models/terrain_direct_distill_v20.npz`, SHA256
`dde3f74bc73b5029f26789a583d7c6d11aac0babe544e2d40d038b89b122f813`.
BC checkpoint `models/terrain_direct_distill_bc_v20.npz`, SHA256
`22d2ca9f32475840d8a53a4f790b37641d59463c65b5aa6db66503ffa9ddad90`.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training_public.terrain_direct_distill_v20 --cache /path/to/dedicated_assets --reference-cache /path/to/dedicated_assets/rough_reference_v04 --output /tmp/direct_distill_v20 --workers 3 --stage-steps 9216
```

## Actual locked outcomes
| Domain | Validation teacher / BC / PPO | Test teacher / BC / PPO |
|---|---|---|
| flat | 8/8 / 0/8 / 0/8 | 12/12 / 0/12 / 0/12 |
| low strip (untrained) | 0/8 / 0/8 / 0/8 | 3/12 / 0/12 / 0/12 |
| raised third strip (untrained) | 0/8 / 0/8 / 0/8 | 0/12 / 0/12 / 0/12 |

Flat BC/PPO all validation and test trials fell; PPO test mean progress
.487m vs BC .196m, true forward unload/recontact pairs87 vs52. This is
partial improvement, not stable locomotion. Low-strip PPO 12/12 falls.
Raised test teacher 3 risks/12, BC 11/12, PPO 11/12 (8 tall contacts,
2 falls, 1 body exit, 1 shared failed support). Raised PPO mean progress
−.0719m and teacher +.544m. Both gates fail, no promotion.

Every heldout attempt audited: 180 trials, 230,259 native 2ms substeps,
maximum aggregate normal force 1621.19N, zero numerical/warning failures.
No successful *learned* replay; teacher success is not a self-trained
controller achievement.

Raw measured training labels have been exactly regenerated from their
native seed trajectories, with original complete teacher episode equality
and per-seed state+action SHA checked. Four numeric NPZ shards
`evidence/terrain_direct_distill_labels_v20_{0,1,2,3}.npz` and index
`evidence/terrain_direct_distill_labels_index_v20.json` contain all 2803
labels; regeneration source `training_public/terrain_direct_distill_labels_v20.py`.
Raw report split losslessly into `evidence/terrain_direct_distill_v20_training.json.xz`,
`..._validation.json.xz`, `..._test.json.xz`, and index with top-level
key order and raw hash. Test rebuilds the exact JSON and checks label shards,
finite weights and actual audit counters.
