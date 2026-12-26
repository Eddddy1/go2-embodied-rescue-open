# v0.21 — full navigation-course goal capture under independent physical shifts

## Scope and locked design

Previous v18 counted a stable stop past the second box, **not reaching the actual green goal**. This stage requires normal native reset, original v14 first-gap and second-gap trajectories, then a third actual goal-return phase: keep heading, defer lateral recenter until rear collision envelope is ≥2cm beyond second box rear, then velocity-feedback command to the original [3.6,0] goal. 15 consecutive 50Hz samples within .18m, planar speed <.12m/s, yaw error<.20rad and upright>.92. No pose assignment or reset after normal origin; no body wrench. This is a complete navigation *course* to its actual site, not victim detection, full rescue or hardware deployment. Simulator pose and known-map geometry remain privileged.

Five fresh domain families identical to v18 parameter ranges: nominal, ground/robot sliding friction×.62–.78, robot mass/inertia×1.10–1.20, original third strip height×1.10–1.22, combined. Actual terrain rays and mass/friction factors verified at time zero. Original tall obstacles and 2ms body AABB ±.8m, obstacle normal force >1N stop unchanged. 10,000N normal force/warnings/nonfinite sanity separately recorded at every 2ms; numerical-invalid success would count failure, all raw attempts retained and common valid results also calculated. All 20 validation seeds (21000–21083) and independent 30 test seeds (21200–21285) are disjoint from earlier experiments, each domain balanced fixed/irregular. Five arms predetermined before test outcome review, no test-based selection. Prefix and physical setup exactly paired across arms.

The five arms:
- Frozen v14 envelope gait baseline + shared final goal-return controller;
- v18 exploratory event-triggered v16 stance-step/v17 snag release, without promoting;
- v19 absolute direct step once after genuine sustained stagnation with four loaded stable feet near third strip; actor profile1, selected leg by live terrain/contact, profile PD gains, original 23.5Nm/30rad/s torque envelope;
- v20 original direct oscillator for one bounded 120-control forward segment after genuine supported handoff, then frozen gait; PD32/.8. Fixed forward phase controller was not trained to follow arbitrary navigation commands.
- v20 distilled actor direct absolute target for same bounded forward segment, PD25/.5. Both direct variants start from measured supported handoff, do **not** invoke frozen teacher inference during direct actuation, and use actual commanded joint targets for policy history on handback. No newly trained v21 policy.

All five arms use the same final goal-return controller after stable second-gap completion; experimental interventions disabled during goal approach. Same 480 second controls and 250 goal-return controls. Direct v19 easy-domain skill is not assumed qualified on this terrain; v20 models failed curriculum. No default promotion.

## Actual native results

250 completed or stopped matched native route attempts, 1,274,347 physical substeps, including 14,280 actual goal-return substeps. Shared first-gap passages 7/20 validation, 18/30 test. Every attempt passed configured numeric sanity audit, peak total normal 2,938.29N (simulator only, not hardware load).

| Cohort / Controller | Both boxes passed | Stable original goal | Contact | Body exit | Fall |
|---|---:|---:|---:|---:|---:|
| Val frozen | 1/20 | 1/20 | 2 | 15 | 0 |
| Val v18 event integration | 2/20 | 2/20 | 1 | 15 | 0 |
| Val v19 absolute step | 1/20 | 1/20 | 2 | 16 | 0 |
| Val v20 direct oscillator | 0/20 | 0/20 | 1 | 16 | 0 |
| Val v20 distilled | 0/20 | 0/20 | 2 | 12 | 5 |
| Test frozen | 1/30 | 1/30 | 4 | 15 | 3 |
| Test v18 event integration | 3/30 | 3/30 | 5 | 14 | 2 |
| Test v19 absolute step | 1/30 | 1/30 | 4 | 18 | 3 |
| Test v20 direct oscillator | 3/30 | 3/30 | 9 | 11 | 2 |
| Test v20 distilled | 0/30 | 0/30 | 3 | 11 | 15 |

All actual stable second-box successes completed the final target too. Conditional on first passage, test baseline1/18, v18 3/18, v19 1/18, v20 3/18, distilled0/18; do not substitute this conditional metric for all attempted. All 30 common numerically valid test attempts; no exclusions.

| Test domain | Frozen | v18 | v19 | v20 | Distilled |
|---|---:|---:|---:|---:|---:|
| Nominal | 1/6 | 1/6 | 1/6 | 1/6 | 0/6 |
| Low friction | 0/6 | 0/6 | 0/6 | 1/6 | 0/6 |
| Mass high | 0/6 | 1/6 | 0/6 | 0/6 | 0/6 |
| Third strip high | 0/6 | 0/6 | 0/6 | 1/6 | 0/6 |
| Combined | 0/6 | 1/6 | 0/6 | 0/6 | 0/6 |

v18 new independent test successes (21244 heavier, 21282 combined); validation one new nominal success, but low-friction validation body exit2→3, overall test contact4→5, nominal exit1→2, so strict gate fails. v19 is verified on isolated easy ground only, in original course 5 actual phase starts in test, zero completed direct phase and 3 added body exits; virtual support shift collides with corridor constraints. v20 original oscillator had 18 actual starts/1,498 direct controls and zero completed bounded direct segment; two extra *route* successes (21223 low friction, 21265 raised strip) after returning to frozen gait, cannot attribute them to independent learned gait success, new contacts4→9. Distilled 18 starts/962 direct controls, zero completed and 15 falls total, state distribution/balance failure persists. All strict overall/subgroup gates false; no default promotion.

## Exact native replay

[Combined stress heldout seed21282](../assets/terrain_goal_course_v21_demo.mp4): friction×.7284, mass×1.1014, third-strip height×1.1527, normal reset x−.003m, baseline fails at second body-clearance exit. v18 diagnostic reaches and stops at (3.5503,−.0187)m, goal error .0531m, stable15 samples, 8,090 native substeps, 24 actual nonzero snag controls, peak body edge .7742m, zero box contact. 17.16s replay exact receipt; selected test feasibility case, not a stable generalization claim.

## Reproduction and evidence

```sh
for split in validation test; do
 for arm in baseline v18 v19 v20 v20_distilled; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m training_public.terrain_goal_course_v21 --output training_runs/course_v21 --split "$split" --arm "$arm" --workers 3
 done
done
python -c "from pathlib import Path; from training_public.terrain_goal_course_v21 import summarize,pack; p=Path('training_runs/course_v21'); summarize(p); pack(p,Path('training_runs/course_v21_packed'))"
MUJOCO_GL=egl python -m training_public.terrain_goal_course_demo_v21 --output training_runs/course_v21_demo.mp4
python -m unittest discover -s tests -p test_terrain_goal_course_v21.py
```

[All-attempt/common eligibility results](../evidence/goal_course_v21/summary.json) · [lossless archive hashes](../evidence/goal_course_v21/index.json). Main remains v0.8; no direct actor promoted.

## Next priorities

v19 demonstrates the first reliable isolated native full footstep, including actual pad landing, but full-width support shifting is unsuited to narrow gaps. v20 both learned direct gait approaches failed even flat progression, so do not scale failing curriculum blindly. Train constrained support-to-swing inside measured lateral margins with bounded shift, then switch from isolated single step to several sequential steps with a verified analytic controller, generate closed-loop corrective training data from learner states (not only teacher-success behavior cloning), and compare long-horizon stability and failure recovery under independent domains before full-route promotion.
