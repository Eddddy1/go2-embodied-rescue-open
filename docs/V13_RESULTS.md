# v0.13 — autonomous first-gap entry, second-gap initialization audit, trigger-time contact intervention

Independent experimental branch extending v0.12. Native MuJoCo evidence only. **First original obstacle now traversed from normal reset in independent test cases; risk gates still fail and second obstacle remains unsolved. No full route, default controller or hardware promotion.** Original scene geometry unchanged; no external pretrained raw tensors or private research material included.

## 1. Normal origin to first original physical obstacle

Two approaches evaluated using original tall box geometry, ideal map/pose, no push and no post-reset pose assignment. Strict body collision-geom AABB at ±.8m and contact force check each 2ms native substep; stable stopped beyond first obstacle. The staged turn/arrival approach uses previously qualified v11 turn, v12 restricted distance and zero-gait brake; 44 native trials +12 repeated initial dev attempts (not independent). Chosen dev 1/4 success from x.057→1.907m, no physical collision (selected development replay); independent val0/6 test0/8, no gate.

The new analytic crab approach sidesteps in open space while preserving forward heading, acquires the negative entrance and continues through first gap. Also evaluate learned predictive sideways command variants using frozen v11 dynamics. 46 native paired/development trials. Dev conservative learned5/6 vs analytic3/6; independent validation2/6 vs analytic5/6, test4/8 both, learned extra body exits. Both learned gates fail.

| Independent fresh paired v12 prefix comparison | v12 strict prefix | Analytic crab |
|---|---:|---:|
| Validation first-gap completion | 0/6 | 3/6 |
| Test first-gap completion | 0/8 | **4/8** |
| Test mean final x | .452m | 1.670m |
| Test physical contact stops | 0 | 1 |
| Test body corridor exits | 0 | 2 |
| Test falls | 0 | 0 |

This independent post-diagnostic cohort (28 full trials) uses a fixed simple analytic crab hypothesis, not test tuning. Test success includes three fixed and one irregular seed. Both risk gates fail because new contacts/body-corridor exits, so no default promotion. Separate crab cohort test includes 4/4 fixed and 0/4 irregular success. Actual normal-origin first gap has thus advanced beyond earlier initialization-only success; next goal is robust irregular terrain entry and second gap, not a whole route claim.

[Staged approach report](TERRAIN_ORIGIN_GAP_V13.md) · [crab report and fresh matched comparison](TERRAIN_CRAB_ENTRY_V13.md) · [9.2s actual selected independent normal-origin test replay](../assets/terrain_crab_v13_demo.mp4).

## 2. Second gap: true initialization audit and native learning

v12 isolated gap initial fixed root height .34m produced physical interpenetration in sampled raised-strip poses. For second gap fresh test mean initial robot/world contact distance −.06180m; corrected initial condition iteratively lifts only at time zero (~.1217m average lift), no initial penetration. This is an initialization audit, not equivalent to same initial state between different heights. Corrected analytic/student paired trajectories use the same corrected initial integration state and original geometry, no resets during live execution. Corrected start is not necessarily balanced stance.

New 59D classifier learns bounded gait command class from actual six-way native branch rollouts from current matched training state; 480 measured labels, 1,000 gradient updates, 229,467 native offline branch substeps +39,075 live substeps, 16 training trials (2 complete). Evaluation counts: 36 validation trials (3 arms ×12) and 48 test trials (3 arms ×16), 100 total live train+evaluation attempts. All validation0/12 and independent test0/16 complete. Test legacy exit4/fall1, corrected contact1/body-exit1/fall1, student contact2/body-exit1/fall0. No promotion. Correct initialization alone does not solve the second terrain strip.

[Full initialization audit/model card](TERRAIN_SECOND_GAP_V13.md) · [numeric model](../models/terrain_second_gap_student_v13.npz) · [native labels](../datasets/second_gap_v13/train.npz).

## 3. Early support intervention at measured fall trigger

Earlier than v12 post-settle braking: intervene at actual measured fall trigger after identical walking/push history and clear original push in all arms. No actual external body wrench during recovery. Same complete trigger integration state; 7 controls of passive delay vs bounded early support/actuator options, then frozen v06. This new origin is trigger XY, 227 controls and native 2ms peak; **not interchangeable with original post-settle displacement protocol**. Fresh 52 attempts (46 eligible); training includes old train-only and fresh train/trigger states, 52 attempts /48 eligible, six full native branches per state =288 branches, 60,229 actual control updates /602,290 physics substeps, 48 labels, 450 optimizer updates.

| New trigger-origin scope | Delayed | Immediate prior | Learned |
|---|---:|---:|---:|
| Independent validation | 3/14 | 2/14 | 2/14 |
| Independent test | 2/22 | 2/22 | 6/22 |
| Test negative | 0/12 | 0/12 | 0/12 |
| Test positive | 2/10 | 2/10 | 6/10 |

Validation fails; no promotion, negative mode unresolved. New test mean trigger peak .975→.943m, mean first upright .389→.346s. Test old protocol v06 strict9/22 shown separately (different origin). One severe native numerical contact artifact (seed130971 positive, both use passive: force peak651,207 N) retained and flagged; do not treat it as real force or safety evidence. Complete raw data and exact replay retained.

[Trigger-time model card](terrain_trigger_support_v13.md) · [numeric model](../models/terrain_trigger_support_v13.npz).

## Next steps
- Preserve successful sideways entry, specifically train terrain-conditional lateral tracking and body-envelope constraint in irregular approaches (reduce the actual new contact/corridor exits). Extend beyond first gap only after matching safe entrance/stop state; second raised-strip locomotion needs its own terrain skill from a valid supported initial stance rather than starting intersecting geometry.
- Explore pre-trigger disturbance detection and earlier foot support availability in a separate fixed-push matched protocol, with physically valid contact diagnostics; no hardware safety claims.
