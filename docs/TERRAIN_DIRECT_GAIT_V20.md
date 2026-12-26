# v0.20 original structured direct phase-gait curriculum

Isolated native low-layer locomotion tasks, not the full rescue route.
No reference ONNX gait action after setup: diagonal phase oscillator with
0.48s period, 0.62 stance duty, 0.13m stride, 0.075m lift, native dummy
MjData inverse-kinematics table (96 phases). Measured phase/contact/proprio
actor (81D) produces 12 joint-target corrections up to ±[.35,.60,.75] rad
per leg around *this direct phase template*, not around externally trained
gait. Actual absolute joint target PD 32/.8, original joint and speed-torque
limits. Native 500Hz finite qpos/qvel, actual conservative collision AABB
±.8m and tall obstacle force threshold >1N. Initial run did **not** check
aggregate 10kN normal force or warning counters every substep; separate
numeric-audit replay may be supplied, not retroactively claim training did.

Curriculum: stage0 flat with strip geometry moved below floor before native
time zero; stage1 original first low strip; stage2 original raised third
strip, alternating fixed/irregular and seeded mass .88–1.12 / friction
.65–1.25 scale. Isolated generated initial pose, penetration correction
before first native step, then actual support settlement; no pose assignment
after native trial begins. All heldout attempts counted including failure
to settle. Strict success requires actual forward displacement (.55/.85/.90m)
plus four measured forward unload/recontact pairs, upright and lateral
bounds; stage2 additionally collision body rear clears actual rotated strip.

Native CPU PPO 3 workers, 512-step rollout per env, 64×64 tanh, 128 batch,
4 epochs, lr=.0003, gamma=.99, GAE=.95, seed202020, zero mean output init.
Independent dev advancement requires risk ≤2 and repeatable completion or
partial progress + actual stepping, not test-driven tuning.
Only stage0 qualified for *training*, then the dev advancement gate failed.
9,216 native PPO transitions, 39 completed training episodes, dev mean
progress −.233m analytic → −.090m learned, both0/6 success and zero valid
forward unload/recontact pairs. **Do not train harder domains without
successful advancement**; frozen stage0 checkpoint is tested as untrained
domain stress in stages1/2.

| Heldout domain | Validation analytic / learned | Test analytic / learned |
|---|---|---|
| flat | 0/8 / 0/8 | 0/12 / 0/12 |
| low strip (untrained) | 0/8 / 0/8 | 0/12 / 0/12 |
| raised third strip (untrained) | 0/8 / 0/8 | 0/12 / 0/12 |

Raised test true unload/recontact forward pairs21→63, but mean progress
−.034→−.025m and body exits0→1. Validation raised pairs18→41, body exits
0→1. No strict gain, no curriculum escalation, no promotion. Contact
phase timing alone and pair counts do not imply successful net locomotion.

Evidence lossless XZ of raw generated report: `evidence/terrain_direct_gait_v20.json.xz`,
867988 bytes, decompressed JSON SHA256
`73abfadc4e77ce860ba9b52e78c385e11d498df70260ca9a6e7aa262152774f6`.
Numeric actor `models/terrain_direct_gait_v20.npz`; original direct oscillator
candidate remains separate from later teacher-initialized attempt.

API `DirectGaitController(e,actor=load_actor(path),center=lane)`,
`start()` admits actual >=3 loaded supports, upright>.90, speed<.18.
`target()` outputs absolute 12 joint targets; `observe()` once after
actual 50Hz control advances phase. Fixed desired forward .30m/s;
not a lateral/yaw navigation-command follower. Host must enforce limits
and physical guards; exploratory only.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training_public.terrain_direct_gait_v20 --cache /path/to/dedicated_assets --reference-cache /path/to/dedicated_assets/rough_reference_v04 --output /tmp/direct_gait_v20 --workers 3 --stage-steps 9216
PYTHONPATH=. python tests/test_terrain_direct_gait_v20.py
```

## Separate locked numerical audit replay
The 120 original validation/test cases were re-executed with unchanged
seeds, checkpoints, direct controller, PD32/.8, but additional every-2ms
finite ctrl/qacc, MuJoCo warning and aggregate actual normal-contact force
10000N guards. All 120 matched original outcome, exact forward progress
and true foot pair count. Actual audited 277,112 native substeps,
peak aggregate normal force 1018.90N, zero warning counter increments.
No numerical-audit failure. This does not retroactively audit PPO training
and does not change failed physical locomotion/risk gates.
Source `training_public/terrain_direct_gait_audit_v20.py`, compact per-case
audit archive `evidence/terrain_direct_gait_audit_v20.json.gz`.
