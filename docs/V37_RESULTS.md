# v0.37 — Native second-gap terminal handoff and bounded release attempt

## Objective and method

v36's fresh low-friction cohort showed the frozen v32 lower corridor course reaching the first passage in 7/12 but final goal 0/12. v37 investigates the live physical second stage rather than tuning the first-stage selector again. Original normal origin, original two boxes and raised third strip, same native physical domains/geometry, same heading-dependent body AABB and tall-contact thresholds, same 20 ms control/2 ms physics, no teleport or pose reset between stages. The candidate first prefix is the exact frozen v32 scalar selector (SHA256 `6e2cd25481c4b3715308a9ee01e63cb3b82bd8d7db2505734dc1e0f6cce6dd79`) with third-party frozen rough gait, not a new joint target policy. Same 480 second-stage and 250 final-goal control budgets; original final goal [3.6,0] m and stable 15-control completion. Controllers use actual measured simulator pose, body envelope and loaded-foot slip/nonfoot force, not domain label. Native physics inherited from v21: per-2ms body-envelope and tall-contact checks/numeric-invalid marking; stage fall guard at native 20ms control boundary. These are simulated, not hardware, sensor-only or safety guarantees.

Arms:
- **baseline:** unchanged original v21 prefix/continuation.
- **v32_lower:** frozen v32 first prefix and original v27 lower second/goal continuation. This is closest matched comparator for new second-only commands. Original baseline uses a different first prefix.
- **terminal:** v27 guarded drive until actual near-target rear clearance; then maintain bounded x/y/yaw feedback to x=TARGET2+.035m, rather than stopping at root target alone. Rear AABB must clear second box rear+.02m before qualifying stable second handoff. If root reaches target before true rear clearance, continue bounded positive advance (.12–.18 m/s). No extra budget.
- **adaptive:** terminal plus measured short-horizon .16 s lateral envelope prediction, bounded .035m bias away from squeezed side only if opposing actual clearance permits; conditional slip-related speed reduction, ≥.28m/s. Also a short support/clearance-gated .49m/s forward pulse (≤18 controls, ≤2 attempts, cooldown25) for stalled strip crossing. It does not attempt to recover from a fall.
- **recovery:** new separate development-motivated diagnostic. Preserve terminal; act on projected inner margin<.035m with outer reserve>.08m by bounded outward velocity increment ≤.10m/s. For actual nonfoot load≥12N, 24-control progress<.015m, |vx|<.08m/s, ≥2 loaded feet, upright>.88, both side margins≥.035m, and rear clearance from first box≥.05m, attempt bounded reverse −.16m/s ≤20 controls or measured retreat≥.065m, then retry +.48m/s ≤30 controls. Max2 attempts, cooldown30, abort if measured posture/corridor reserve fails. A retry ending by budget is not physical release success. All checks use actual state with no reset. This is a heuristic bounded command release attempt, not a validated low-level learned recovery skill.

The frozen v27 lower goal continuation is shared across all non-baseline arms. Candidate terminal readiness is stricter than original v27 stage readiness (which may pass based on root x and stability before actual rear clear); goal still requires actual rear clearance before lateral return.

## Development-only diagnosis before locked cohorts

Independent normal-start seeds dev37000–01 nominal, 37020–23 low friction, 37040–41 high mass, 37060–61 high strip, 37080–81 combined. Initial four arms measured before designing recovery; add recovery as its separate fifth development arm, preserving original data. No modification to terminal/adaptive parameters based on test; original initial dev receipts have pre-recovery diagnostic schema (new recovery counters absent/zero), all physical records preserved.

| Dev (12 each, all actual attempts) | First | Second | Final goal | Contacts | Body exits | Falls | Numeric valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 7 | 1 | 1 | 3 | 6 | 0 | 12 |
| v32_lower | 7 | 2 | 2 | 3 | 2 | 1 | 12 |
| terminal | 7 | 2 | 2 | 3 | 2 | 1 | 12 |
| adaptive | 7 | 2 | 1 | 3 | 3 | 2 | 11 |
| recovery | 7 | 2 | 2 | 4 | 2 | 1 | 12 |

Low-friction dev: baseline first3/4 and 1 final goal; v32/terminal/recovery first4/4 and 2 goals; adaptive first4/4 and one goal, one numeric-invalid row. No aggregate dev improvement against closest v32 comparator. Terminal changes end-of-stage behavior but does not reach more second passes. Adaptive introduces an extra fall and numerical-invalid attempt; two actual stall pulses both abort after just one control. Recovery sees four actual attempts,78 reverse controls and120 retry controls, ends all four bounded attempts by the retry/strip logic but does not raise goal count; contact count increases. Keep all failed variants and diagnose rather than cherry-pick.

Actual v32 dev second failures:
- Nominal seed37000 and combined37080 timed out near x=2.072m / 2.074m while raised strip rear not clear, with measured nonfoot load peaks72.1N /76.4N. These indicate body/leg snag or loading and progress stagnation, not just end-of-stage braking.
- Low-friction37021 and high-strip37061 stopped at actual inner-side contact near root x=2.362m, inner envelope margin −.086m /−.087m. Outer margin remained .140m/.175m respectively. It motivated gated outward correction in recovery.
- Low-friction37020 timed out with strip rear clear but second box rear not clear (root x=2.719m, minimum inner margin .023m, peak nonfoot138.7N).
- The v32 dev second-failure phase split was 4 before strip rear clearance and one after strip but before tall-box rear; zero after tall-box rear. Terminal alone cannot prevent failures that happen long before it activates.
These are measured phase observations, not causal proof or estimates of real robot behaviour.

## Locked evaluation protocol

Fresh validation seeds37200–01, 37220–23, 37240–41, 37260–61, 37280–81 (12); fresh test37400–03, 37420–27, 37440–43, 37460–63, 37480–83 (24); disjoint from dev and other versions. The low-friction domain is deliberately weighted (4 validation/8 test). All five arms matched exact physical setup (including state SHA), seed and initial xy. Candidate v32 prefix hash, native substeps, handoff, first status, diagnostics and measured prefix summary asserted identical to v32_lower per seed. Each controller locked before this collection; no retuning using locked outcomes.

Measurement at each second 20 ms control exposes actual 3D position/velocity, upright/yaw, body AABB bounds, foot-load count, measured loaded-foot slip, nonfoot load, aggregate normal-force peak, command and phase. Phase 0 = rear AABB has not cleared third strip far edge; phase1 = strip rear clear, second tall box rear not clear; phase2 = second tall box rear+.02m clear. This physical localisation includes partial terminal control measurements (recorded from native result) but does not prove causation. Dev full per-control measurement traces retained, locked receipt summary and native full second/goal trajectory hashes retained.

### Validation (all 12 attempts per arm)

| Arm | First | Second | Qualified goal | Contacts | Body exits | Falls | Numeric valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 5 | 2 | 2 | 3 | 6 | 0 | 12 |
| v32_lower | 5 | 3 | 2 | 3 | 6 | 1 | 12 |
| terminal | 5 | 3 | 2 | 3 | 6 | 0 | 12 |
| adaptive | 5 | 2 | 2 | 3 | 6 | 0 | 12 |
| recovery | 5 | 2 | 1 | 4 | 6 | 0 | 12 |

All 60 validation courses numerically eligible; common-numeric and all-attempt sets identical. Terminal removes one downstream fall but changes it to timeout, not a new full goal. Low-friction validation frozen v32 and all three candidates first2/4, final goal 0/4. Adaptive pulse attempts2 (13 actual controls, two aborts). Recovery reverse/retry not activated on validation; only 17 measured outward-margin corrections. No candidate qualifies on validation; locked test used unchanged to examine generalisation.

Development numeric-invalid receipt: adaptive seed37023 low-friction GOAL_FALL, measured peak aggregate normal force 651,176.10 N, archived and included in all attempts; no hidden success. Development actual 60 courses/355,737 physics steps, 59 numeric-valid. Validation 60/311,343 steps.

### Test (all 24 attempts per arm, fresh locked seeds)

| Arm | First | Second | Qualified goal | Contacts | Body exits | Falls | Numeric valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 10 | 2 | 2 | 2 | 13 | 0 | 24 |
| v32_lower | 8 | 2 | 2 | 5 | 12 | 0 | 24 |
| terminal | 8 | 2 | 2 | 5 | 12 | 0 | 24 |
| adaptive | 8 | 1 | 1 | 6 | 13 | 0 | 24 |
| recovery | 8 | 2 | 2 | 6 | 11 | 0 | 24 |

All 120 test courses numerically valid and all matched seeds retained in common-numeric analysis. Terminal exactly ties v32's successful seeds; recovery also ties the same successful seeds (and increases contact count by one while decreasing exits by one). Adaptive loses one goal. No actual new goal is added relative to closest second-stage comparator. Conditional second completion given first pass: baseline2/10, v32/terminal/recovery2/8, adaptive1/8; all-attempt table remains the primary metric.

| Domain/family | baseline first/goal | v32 first/goal | terminal first/goal | adaptive first/goal | recovery first/goal |
|---|---|---|---|---|---|
| nominal (4) | 2/0 | 2/0 | 2/0 | 2/0 | 2/0 |
| low friction (8) | 3/1 | 3/2 | 3/2 | 3/1 | 3/2 |
| mass-high (4) | 2/0 | 1/0 | 1/0 | 1/0 | 1/0 |
| strip-high (4) | 2/1 | 2/0 | 2/0 | 2/0 | 2/0 |
| combined (4) | 1/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| fixed (12) | 8/2 | 6/1 | 6/1 | 6/1 | 6/1 |
| irregular (12) | 2/0 | 2/1 | 2/1 | 2/0 | 2/1 |

The table cells are two counts, not fractions. The new low-friction test is not matched to v36's different low-friction seed group; v32's 2/8 goals are the newly measured control anchor, not an improvement attributable to v37. Test recovery low-friction contact count3 vs v32's2, exits3 vs4. Both candidates with unchanged v32 prefix inherit fewer first passages than baseline in this cohort.

### Measured failure localisation and active release

| Test arm | First passed but second failed | Phase0 before strip rear clear | Phase1 before box rear clear | Phase2 rear clear |
|---|---:|---:|---:|---:|
| baseline | 8 | 7 | 1 | 0 |
| v32_lower | 6 | 5 | 1 | 0 |
| terminal | 6 | 5 | 1 | 0 |
| adaptive | 7 | 4 | 3 | 0 |
| recovery | 6 | 5 | 1 | 0 |

The terminal intervention cannot address the failures when the body is still on the raised strip; only 62 terminal controls on terminal-profile test. Adaptive actual margin correction284 controls and36 slip slowdown controls; no stall pulses activated in test. Recovery actual test margin corrections22, terminal controls50, six actual reverse/retry attempts in three courses, totaling120 reverse and180 retry controls. All six attempts timed out the retry budget (not actual strip exit or recovered stationary stance), and all three courses still stop at SECOND_TIMEOUT, measured phase0. There are no reverse/retry-active successful missions.

| Recovery test seed | Domain | Native substeps | Final x (m) | Peak measured nonfoot (N) | Peak loaded slip (m/s) | Reverse / retry controls | Terminal |
|---|---|---:|---:|---:|---:|---:|---|
| 37402 | nominal | 9960 | 2.08699 | 142.86 | .91335 | 40/60 | SECOND_TIMEOUT |
| 37460 | strip-high | 9420 | 2.08308 | 183.65 | 1.27982 | 40/60 | SECOND_TIMEOUT |
| 37462 | strip-high | 9530 | 2.09933 | 191.17 | 1.18621 | 40/60 | SECOND_TIMEOUT |

These locations and substantial nonfoot contact loads support the research priority of physical low-layer contact release/traction and gait adaptation, rather than more root-target stopping adjustments. No successful release claim based on the mere six completed command schedules. Their v32_lower comparator statuses are also all SECOND_TIMEOUT. A high-load ground/model contact is not necessarily a tall obstacle collision, and the measured causes remain associative.

Actual terminal successes: test low-friction seed37422 (7980 physics steps, .07650015m goal error, .75569916m peak edge, 0N tall contact,29 terminal controls) and 37427 (7780 steps,.05977806m,.77796124m,0N,33 terminal). Both are same successful seeds as v32_lower; neither newly repairs a failed v32 case. Recovery profile successful cases are again these two seeds, with no actual release activation; seed37427 uses 12 outward-margin corrections and terminal. The only adaptive test success is 37422, with 29 margin and3 slowed controls, no stall.

## Physical budget and gate

| Split | Actual native courses | Actual 2ms physics substeps | Numeric valid |
|---|---:|---:|---:|
| Development (initial four + recovery additional arm) | 60 | 355,737 | 59 |
| Locked validation | 60 | 311,343 | 60 |
| Locked test | 120 | 627,549 | 120 |
| Locked subtotal | **180** | **938,892** | **180** |
| Total | **240** | **1,294,629** | **239** |

The dev numeric-invalid row remains in all attempts; dev common-valid seeds11/12. No locked numeric-invalid exclusions (common validation12/12, test24/24). Replay renders are not counted again in experimental physics budget.

Unchanged v30 strict gate requires aggregate improvement in first AND final goal, and no domain/family first/goal/numeric/safety regression, versus both baseline and v32_lower, validation and test, full all-attempt and common-numeric. All three variants fail. With unchanged first prefix, the first improvement criterion cannot hold against v32; this is explicitly retained rather than relax original project admission. A separate predeclared, scoped **second-stage** diagnostic requires first non-regression, aggregate second AND final goal improvement, per-domain/geometry-family first/second/final/numeric non-regression and all original risk non-regression. It also fails all three variants. No default policy change, no actor training/model weights or real-robot claim.

## Reproduction

Pinned public assets and training environment. Run initial complete dev or reproduce only the additional recovery arm without discarding originals. No heldout-driven retuning.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/go2-v37-mpl
python -m training_public.terrain_second_handoff_v37 --split dev --workers 3 --out /tmp/v37_repro
python -m training_public.terrain_second_handoff_v37 --split validation --workers 3 --out /tmp/v37_repro
python -m training_public.terrain_second_handoff_v37 --split test --workers 3 --out /tmp/v37_repro
python -m unittest discover -s tests -p 'test_terrain_second_handoff_v37.py' -v
```

Source API for separate frozen integration research: `worker((cache,ref,seed,domain,arm), first_arm='v32_lower', detail=False)`. Candidate arm `terminal`, `adaptive`, or `recovery`; alternate first_arm `baseline`, `inward_reserve`, `inward_slip` (v36), or supplied live prefix callable. Alternate first-arm data is **not** part of v37 comparison. `SecondController(e,profile).command(passed)`, `ready(row,passed)`, `diagnostics()` exposes measured native commands/strict terminal readiness. No reset at first-to-second transition. A complete native v37 route receipt is returned.

Evidence: [evidence/second_handoff_v37](../evidence/second_handoff_v37/) includes original 4-arm dev records and separate recovery dev arm, locked validation/test native receipts and [summary](../evidence/second_handoff_v37/summary.json); exact split/setup/prefix and quantitative metrics rechecked on loading. Per-arm XZ JSON records hold full dev second-stage per-control physical measurements, archived native second/goal trajectories, per-case failure status, numerical validity and physical phase summaries. All individual archive files <880KB. Freeze original v32 weights; no new trained policy/checkpoints.

### Selected exact failed release replay

[recovery_timeout_demo.mp4](../evidence/second_handoff_v37/recovery_timeout_demo.mp4) is the actual nominal test failure 37402, not a selected success reel. Two real bounded attempts (40 reverse/60 retry controls total), 9,960 physical steps, final x=2.08698698m, SECOND_TIMEOUT phase0; 0N tall obstacle contact and peak outer edge .71868020m. Native renderer asserts the entire archived receipt equals the replay before encoding. The [JSON sidecar](../evidence/second_handoff_v37/recovery_timeout_demo.json) includes both actual release-start events, measured nonfoot and clearance, and exact failure status. Every sidecar physical field matches the archived row; H264 640×360 full decode passed, 349 frames/20.94s.

```bash
MUJOCO_GL=egl python -m training_public.terrain_second_handoff_demo_v37 \
  --archive /tmp/v37_repro --arm recovery --seed 37402 \
  --out /tmp/recovery_timeout_demo.mp4
```

This replay demonstrates the unresolved physical snag despite real bounded reverse/retry execution. No successful release or policy promotion claim.
