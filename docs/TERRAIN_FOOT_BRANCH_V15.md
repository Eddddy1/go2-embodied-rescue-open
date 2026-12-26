# v0.15 supported second-strip: low-level branch teacher and raw native diagnosis

## Retrospective failure analysis (not training/evaluation seeds)

Re-executed the original v14 envelope continuation from normal reset on frozen prior failed seeds 14504, 14506, 14510 and successful irregular 14505. The new instrumentation has exact same first prefix, final position and native substep count as v14. In the x=2.00–2.22m window with forward command >.15m/s, all three failed fixed scenes had sustained speed deficit, essentially zero actuator torque saturation, and different support failure modes.

| Old seed | Mean commanded/actual forward m/s | Stalled controls / window | Non-foot normal force (N) | Loaded feet (mean) | Clipped torque samples |
|---|---:|---:|---:|---:|---:|
| 14504 fixed timeout | .376 / .0120 | 398/433 | 78.38 | 2.82 | 0% |
| 14506 fixed timeout | .410 / .0068 | 443/458 | 1.51 | 3.96 | 0% |
| 14510 fixed timeout | .416 / .0114 | 433/459 | 112.22 | 2.13 | .0163% |
| 14505 irregular success | .412 / .369 | 0/30 | 5.44 | 2.27 | .667% |

Stall threshold |world vx|<.08m/s. Foot IDs are actual collision geoms. 14504's FR leg has 70.34N mean non-foot contact, while 14510 has 50.72N FL and 29.64N FR leg contact; 14506 has near all feet loaded without progress and essentially no snag. These are simulator measurements, not hardware forces or proof of causal attribution. Increasing maximum torque is not supported by these receipts. Distinguish blocked/snagged foot from ineffective gait phase initiation. Full lossless data: [retrospective](../evidence/foot_branch_diagnose_v15/index.json).

## Training and closed-loop heldout evaluation

Original v14 analytic normal-start prefix and envelope high-level command are unchanged. After actual stable measured first-gap stance, collect 90D features (55D proprioceptive/terrain response features, actual four-leg load/slip/nonfoot contact, foot clearance and forward height preview, projected foot velocity and position, body envelope bounds, remaining X). Native 235D gait remains frozen. Five discrete low-level residual templates: zero, small lift, lift+forward, single-foot, snag retract. Height preview from actual ground rays; DLS differential Cartesian-to-joint target mapping; bounded foot displacement x±.045m, y±.015m, z±.075m and joint residual ±.10/.22/.25 rad per leg, joint and original speed-dependent torque limits remain. Swing/load and snag gating avoid indiscriminate support-foot lift. This is a learned residual *selector*, not an independently trained gait or PPO.

Train-only exact integration state branch teacher executes each template for 10 control steps (200ms) with physical 2ms contact/body guard. Rank safety first, then actual progress, centering/yaw/upright. Restore full integration state, reference policy history, time, counters exactly between branches; no resets/teleports in heldout live trajectory. 16 normal-reset training attempts, 8 reached stable handoff, 2 completed both gaps. 222 actual decision labels, 1,110 native branches, 110,439 teacher branch physics substeps; 90,113 train live substeps. 1200 AdamW updates on normalized 90→64→32→5 classifier. Class counts [168,47,6,1,0]; strong zero-class imbalance is a real limitation. Train/validation/test seed namespaces disjoint. Test all attempts remain in denominator even if prefix fails.

| Split / mode | Both-gap success | Actual whole-body rear clears raised strip | Contact | Body exit | Fall | Stall control samples |
|---|---:|---:|---:|---:|---:|---:|
| Val baseline | 0/8 | 1 | 1 | 4 | 0 | 667 |
| Val heuristic | 2/8 | 3 | 1 | 4 | 0 | 73 |
| Val student | 1/8 | 1 | 1 | 4 | 0 | 416 |
| Test baseline | 0/12 | 0 | 1 | 7 | 0 | 1725 |
| Test heuristic | 2/12 | 3 | 1 | 9 | 0 | 411 |
| Test student | 0/12 | 0 | 1 | 7 | 0 | 1699 |

Val has 3 actual first-gap handoffs and test 5, identical across modes. Test conditional heuristic 2/5 vs baseline/student 0/5. Student applied 249 nonzero residual controls (test); actual heuristic 373. Whole-body rear clearance computed against actual third strip's rotated geom xmax, not just root progress. Heuristic reduces measured stalled control samples, but episodes can end early on failures, so denominator/time differences matter. New exits make heuristic fail strict test safety gate; student validation gate passes but test fails, no promotion. The 76 live normal-start attempts consumed 435,451 physics substeps (104,703 second phase), plus separate 110,439 branch substeps. Exact native fixed test seed15568 heuristic replay [video](../assets/terrain_foot_branch_v15_demo.mp4): 9,170 substeps, 129 nonzero joint residual controls, no box contact, peak body edge .753535m; not learned success or proof of generalization.

## Guarded residual follow-up

Fresh development/validation/test seeds (8/8/12). Same higher-level controller, initial prefix and geometry. Restrict low-layer residual spatially to third-strip region with measured body envelope/yaw margin. Alternative single-leg step-initiation attempts a bounded lift/reach/release sequence only after 15 stalled controls and ≥3 loaded feet. Its trigger never activated on development cohort; it tied guarded lift and was not selected. This is a **diagnostic**, not a trained or validated phase controller. Development selected guarded lift by predeclared rank despite gate failure.

| Split | Baseline both gaps | Guard both gaps | Base→guard body exits | Base→guard falls |
|---|---:|---:|---:|---:|
| Dev | 2/8 | 1/8 | 4→5 | 0→0 |
| Val | 1/8 | 1/8 | 5→7 | 0→0 |
| Test | 1/12 | 2/12 | 8→7 | 0→1 |

Test contacts1→1, 7 identical handoffs. Test rear strip clearance3→3. All strict gates fail, no promotion. 64 actual matched normal-reset attempts, 344,974 physics substeps, including 70,169 after first gap. [Guard receipts](../evidence/strip_guard_v15/index.json).

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training_public.terrain_foot_branch_v15 --output training_runs/foot_branch_v15 --workers 4
python -m training_public.terrain_foot_receipts_v15 --source training_runs/foot_branch_v15 --output training_runs/foot_branch_packed_v15
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training_public.terrain_strip_guard_v15 --output training_runs/strip_guard_v15 --workers 4
MUJOCO_GL=egl python -m training_public.terrain_foot_branch_demo_v15 --seed 15568 --output training_runs/foot_v15.mp4
python -m unittest discover -s tests -p test_terrain_foot_branch_v15.py
```

Model and labels are project-owned numerical artifacts. Code validates actual bounds, same-machine zero residual parity, exact native branch state restoration, and lossless compressed archive source SHA. All figures simulation-only; no external raw weights, no real robot or full rescue claim.
