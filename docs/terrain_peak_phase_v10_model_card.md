# v0.10 native two-window peak-constrained recovery search

**No candidate promoted.** v0.8 recenter remains terminal-bound only; neither v0.10 candidate passes peak-bound validation/test. No real robot, route integration or deployment safety claimed. Uses public native actual walking-fall snapshots and frozen v06 BC prior (teacher-dependent attribution inherited); no external original weights downloaded or distributed. Starting captured full integration state and exact-state restore are inherited from v07. All trial trajectories continue native physics, no physical pose editing. Existing prior observations and controller are unchanged except bounded diagnostic action corrections.

## Peak alignment and optimization

The metric is terminal stable stance (unchanged 4.4s, final continuous ≥1s above upright .94, supported height .24–.43m, speed <.18m/s, angular speed <.4rad/s, ≥3 loaded feet, final displacement <.65m) **and** peak planar displacement ≤.65m measured from captured fallen-state origin every **native 2ms substep**, not just at the 20ms control steps. Same instrumented PeakRig is used for direct, v06, v08 recenter live-rig and candidate. Unlike the previous truncated train objective, all candidate runs continue to horizon unless existing >1.5m termination or nonfinite state.

Fourteen parameters: two early time windows each with frozen-prior/mirrored-prior blend, raw-action scale, signed hip/side-thigh/side-calf correction; measured local angular velocity and body-frame displacement feedback, measured initial projected gravity gate and duration. Gate and all feedback use sensor/simulator state, not perturbation direction labels. Correction tapers as upright, is clipped to bounded raw and native joint/torque limits; no hardware control claim. CEM 10 population×4 generations, deterministic train-only subset of all 12 eligible v09 train and 8 v08 train (six negative, two positive) =20 eligible, twelve negative/eight positive, ten each geometry. No previous heldout used for fitting. One baseline arm directly invokes v06, prior noninferiority by direction/geometry is prioritized then peak success, terminal success and mean peak. 172,091 actual candidate control steps, 1,720,910 native physics substeps, 800 candidate rollouts. Frozen checkpoint before new seed generation. Primary validation seeds100940–100947 (16/16 eligible), test100960–100971 (23/24).

Primary strict training7/20 vs6/20, negative1/12 vs0, positive6/8 unchanged; terminal8/20 vs7, mean negative peak .993m vs .910m. This is not heldout improvement.

| Primary fresh | direct | v06 | v08 recenter | candidate |
|---|---:|---:|---:|---:|
| Validation peak+terminal | 0/16 | 8/16 | 8/16 | 8/16 |
| Validation terminal only | 0/16 | 8/16 | 11/16 | 8/16 |
| Test peak+terminal | 1/23 | 11/23 | 11/23 | 11/23 |
| Test terminal only | 1/23 | 11/23 | 19/23 | 12/23 |
| Test negative peak strict | 0/12 | 0/12 | 0/12 | 0/12 |
| Test positive peak strict | 1/11 | 11/11 | 11/11 | 11/11 |
| Test negative mean peak | 1.186m | .944m | .944m | .968m |

Both gates fail; no promotion. Fresh peak successes flat6/12 and strip5/11 for all learned arms. Candidate terminal fails noninferiority vs v08. Independent chronology (frozen primary negative test only): original cap crossing precedes first upright 10/12; candidate 2/12, median upright .389→.255s, crossing .309→.301s. Faster orientation did not arrest translation; all12 still breached. Diagnosis only, not used for selection.

## Separate peak-priority variant

Before reading primary heldout results, predefined select from primary **train-only** search and two additional CEM generations of eight candidates (320 candidate rollouts) using no heldout. Priority strict peak count/nonregression, then fewer breaches, smaller mean peak, terminal last. Extra 70,121 actual control steps, 701,210 native 2ms physics steps. Total across both searches 242,212 controls / 2,422,120 physics steps, 56 candidate evaluations (1,120 candidate rollouts). Train strict7/20, breaches9 vs11, mean peak .622m vs .685m; negative mean .805m vs .910m. New validation101040–101047 (15/16 eligible) and new test101060–101071 (24/24 eligible).

| Secondary fresh | direct | v06 | v08 recenter | candidate |
|---|---:|---:|---:|---:|
| Validation peak+terminal | 1/15 | 8/15 | 8/15 | 7/15 |
| Validation terminal only | 1/15 | 8/15 | 10/15 | 9/15 |
| Test peak+terminal | 3/24 | 12/24 | 12/24 | 12/24 |
| Test terminal only | 4/24 | 12/24 | 20/24 | 12/24 |
| Test negative peak strict | 0/12 | 0/12 | 0/12 | 0/12 |
| Test positive peak strict | 3/12 | 12/12 | 12/12 | 12/12 |
| Test negative mean peak | .895m | .968m | .968m | .932m |

Secondary heldout mean negative peak improves modestly (~3.7%) but every negative case breaches .65m, no strict gain and validation regression. Both fail. No claim of peak-bounded repair. v08 terminal recenter remains separate engineering improvement but is not pathwise safe.

## Reproduction

Run in repository root after public pinned assets fetched:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m training_public.terrain_peak_phase_v10 --output training_runs/peak_phase_v10
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m training_public.terrain_peak_priority_v10 --primary training_runs/peak_phase_v10 --output training_runs/peak_priority_v10
python -m unittest discover -s tests -p test_terrain_peak_phase_v10.py
```

Primary and secondary numeric 14-parameter NPZ checkpoints in models/, experiment receipts in evidence/terrain_peak_phase_v10.json.gz and evidence/terrain_peak_priority_v10.json.gz (lossless JSON gzip); chronology in evidence/terrain_peak_phase_v10_chronology.json. Four actual compact state shards in evidence/dynamic_fall_v10_data/ with manifest and per-state/full-history hashes. Native full histories regenerate with exact fixed seeds. Both candidates remain diagnostic. The actual historical search included zero parameter arithmetic interpolation (small floating-point difference); subsequent zero fast-path fix calls the original prior exactly; nonzero candidate calculation unchanged. Actual direct baseline had no interpolation. Exact independent frozen nonzero test replay after fix is recorded in evidence/terrain_peak_v10_replay.json. No code from protected private repository used. No real robot or collision envelope proof.
