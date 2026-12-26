# v0.22 — MimicNow-inspired native reference sequence and explicit reliable region

## Scope and algorithm
This is an **inspired adaptation**, not an implementation or result reproduction of MimicNow (arXiv:2612.39768). No external reference trajectories, learned parameters, data, paper benchmark, simulator model or pretrained weights are copied. The project-owned v19 isolated physical step is used as a self-generated reference teacher. We compose six consecutive native steps with alternating legs FL/RR/FR/RL, using actual physical recontact, then 12 native hold controls before the next measured supported activation. No pose assignment, reset, wrench or trajectory teleport between steps. Initial placement and physical settled support occur strictly before the matched sequence; this is an isolated local sequence, not normal-start course completion.

The constrained teacher is model-free geometry/admission, not learned reinforcement or imitation optimization. It uses measured collision geom AABB, current COM and three stance feet; the desired COM shift is projected onto a finite grid in the inner support triangle (all barycentric coordinates ≥.08), restricted by a .105m shift cap and the actual corridor translation interval leaving .015m reserve. It rejects no-support, empty triangle/translation region, destination footprint outside buffered corridor, native ray measured landing spread >.045m or local terrain rise >.11m. Desired virtual root lateral target is also clipped during execution using actual current AABB translation interval. If no leg is reliable, abstain. The geometric grid is an approximate *planned* feasibility constraint, not a certificate that actual dynamic COM remains inside the support polygon or actual collisions cannot occur. Same v19 absolute Cartesian target and actuator-only support preload, profile 1, native PD and torque-speed limits are used. No trial is tuned after test observation.

For every 2ms native substep: actual full body envelope, tall-obstacle normal contact >1N, nonfoot normal >5N, fall (<.55 upright or <.19m height), warning/nonfinite/total normal >10,000N numerical sanity checked. The force sanity threshold is diagnostic, not a physical hardware rating. Each step uses v19 strict physical unload/lift/forward/recontact dwell and at least 2 other loaded feet since unloading. At least 4 consecutive strict steps without risk is local sequence success, 6 separately reported. Physical readiness all four feet loaded, slow stable body sustained 10 controls. Unmodified v19 comparator uses identical leg order but no projection or alternate feasible-leg admission. All attempted seeds including pre-skill readiness failures retained.

## Predeclared scenes
Four train and four independent test seeds each in flat open floor, broad 2.6/4.0cm physical raised pad, synthetic wider physical wall corridor [-.48,.48] with initial ±.15m offset, and actual original rubble + two tall-box geometry from v09 in the second lower-side corridor [-.8,-.22] with isolated time-zero body x≈1.99 on third strip. This narrow placement is deliberately difficult; it is not a live first-gap handoff or equivalent to full-route readiness. Original fixed raised strip and boxes retained. Only initial pre-time-zero penetration correction allowed. Native physical settle uses direct stand before onset, then no root edits. All scene and seed lists are in source/receipts.

## Actual results
| Split / scene | v19 ≥4 / six | Projected ≥4 / six | Ready (each) | Risk stops (each) |
|---|---:|---:|---:|---:|
| Train flat | 4/4 | 4/4 | 4/4 | 0 |
| Train pad | 4/4 | 4/4 | 4/4 | 0 |
| Train wide | 4/4 | 4/4 | 4/4 | 0 |
| Train actual narrow | 0/4 | 0/4 | 0/4 | 4 pre-onset |
| Test flat | 4/4 | 4/4 | 4/4 | 0 |
| Test pad | 3/4 | 3/4 | 4/4 | 1 |
| Test wide | 4/4 | 4/4 | 4/4 | 0 |
| Test actual narrow | 0/4 | 0/4 | 0/4 | 4 pre-onset |

Both arms complete 67 strict steps total in the 16 independent attempted test seeds, 11/16 all-attempt six-step success or 11/12 conditional on readiness. The projected teacher's mean body progress test flat .200m vs .202m v19, pad .127m vs .131m, wide .200m vs .202m. Actual test wide minimum corridor margin .0724m projected vs .0780m v19; reserve remains positive, but projection **does not improve observed margin**. Mean COM projection perturbation is only ~4mm on these easy scenes. All actual narrow seeds (4 train and 4 test) fail physical readiness by nonfoot contact during settlement before any step; cannot claim narrowed-region improvement or safe mobility there. One heldout pad seed 220953 fails after one step in both arms (nonfoot contact, observed peak 495.9N v19 /544.6N projected; simulated contact diagnostics, not hardware loading). Projected pad failure mean progress similarly lower; do not hide this failure.

Verdict: actual continuous easy-domain motion is new evidence versus v19's isolated single step, but deterministic reliable-region projection did not beat unmodified v19 on matched heldout cases and does not solve difficult actual narrow strip. **No default promotion or claim of safety.** Route integration in v24 is a separately bounded exploratory comparison, not qualified original-strip skill.

## v23 reference data handoff
Every ready projected **training** episode retained: 12 native episodes, each six actual steps; 13,399 native controls / 133,990 2ms substeps, no failures within these 12 sequences. Narrow train attempts retained in report but no eligible trajectory (no synthetic replacement). No heldout episodes appear in training data. Native full integration chain stored in 48 numeric-only NPZ shards, maximum 200,643 bytes. Each shard has N+1 state rows for N control transitions, exact equality of adjacent shards verified. Dataset index contains seed/scene/outcome, count, every file's SHA256, exact source capture digest and phase schema.
- state_chain float64 [N+1, mjSTATE_INTEGRATION]: pre-state and actual subsequent native state.
- target float32 [N,12]: absolute commanded joint reference.
- contact_load float32 [N,4]: measured pre-control normal foot forces.
- phase int8 [N]: SHIFT/LIFT/REACH/LOWER/RECONTACT/HOLD.
- margin float32 [N,2]: actual pre-control lateral AABB clearance.
- feature float32 [N,23]: v19 observed state, selected leg one-hot.
- gains float32 [N,2]: exact kp,kd; step int16 [N], episode-local step index.

These are self-generated simulator references for local imitation/correction learning, including deterministic geometry guard, not expert guarantees or paper data. No fit/optimization performed in v22; v23 handles training. Full raw train/test traces and per-step phase receipts in `evidence/mimic_sequence_v22/{train,test}_{flat,pad,wide,narrow}.json.xz`; numeric dataset in `evidence/mimic_sequence_v22/reference`. No project-external tensors redistributed.

## Reproduction and live adapter
```bash
python -m training_public.terrain_mimic_sequence_v22 --mode train --output /tmp/v22_seq
python -m training_public.terrain_mimic_sequence_v22 --mode test --output /tmp/v22_seq
python -m unittest discover -s tests -p test_terrain_mimic_sequence_v22.py -v
```
For diagnostic live continuation in native v21/v24 FootProbe, use `SequenceTeacher.from_env(e,bounds=(-.8,-.22),projected=True).start_next()` after separately sustained all-four-supported slow stall gate. Returns live v19-compatible absolute `target(), kp, kd, observe()`, or None with explicit rejection reasons; no actuation or reset performed inside adapter. Apply the same actuator clamp/2ms original edge, force, numerical and fall checks; after done use at least 12 native hold controls then recheck actual readiness; max six, abort upon any risk or failed admission. Course remains separate. Selected native test pad silent replay is provided; its success is one actual six-step trial, not all pad or original corridor success.
