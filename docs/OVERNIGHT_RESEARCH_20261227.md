# Go2 disaster-rescue research: overnight experiment ledger, 2026-12-27

Scope: civilian rescue simulation. All experiments are on separate branches;
the stable public main and original private repository were not changed.
Each three-stage batch contains implementation/evidence and independent
evaluation, not 48 independent trained models. All route counts include
failures and repeated arms/domains; they are not counts of distinct layouts.
Native dynamics steps are 2 ms MuJoCo steps; static sensing and gradient
updates are separate units. No new physical-robot evidence.

| Stages | Focus and measured result | Main decision |
|---|---|---|
| [46–48](V48_RESULTS.md) | Support replant: matched test all 3/24 goals; one replant increased support triangle .02518→.03961 m², but residual nonfoot force 81.42 N >12 N. | Not a strict recovery. |
| [49–51](V51_RESULTS.md) | Early snag prevention: locked reverse/v40/early goals 1/2/1 of 24; one strict local step subsequently hit another obstacle. | No full-route gain. |
| [52–54](V54_RESULTS.md) | Step handoff: test reverse/v40/early/center goals 5/5/3/3; smoother target transient did not recover full-route performance. | Stop this recovery family. |
| [55–57](V57_RESULTS.md) | Support uncertainty from scratch: 6,000 frames, 18,000 corridor labels, 2,590 gradient updates; stress recall only 15.30% vs frozen 42.23% for extra feature arm. | Not promoted. |
| [58–60](V60_RESULTS.md) | Frozen residual correction: another 6,000 frames and 2,590 updates; nominal/stress recall declined, calibration failed independent risk thresholds. | Not promoted. |
| [61–63](V63_RESULTS.md) | Redundant rays/third view: 4,800 static frames; extreme reference validity 83.75→99.13%, MAE 11.8→7.2mm, unsafe false support 2→7/606. | Better sensor coverage alone is insufficient. |
| [64–66](V66_RESULTS.md) | Occupancy memory: original grid arms 0/16; physical command probe found vx ≤.30 m/s barely moved under tested PPO; .40/.48 commands produced .209/.272 m/s. | Diagnose command interface. |
| [67–69](V69_RESULTS.md) | Stable lookahead: scan/map 3/16 goals versus old 0/16; conservative but still fails U/stagger. | Move to clearance consistency. |
| [70–72](V72_RESULTS.md) | .55m inflation + soft clearance: memory 5/16→9/16, all original wins retained, zero observed contacts/falls/exits; GRU 9/16 with seven contacts. | Candidate, not default. |
| [73–75](V75_RESULTS.md) | Heading realignment: four U travels .536/7.712/3.466/.518→7.480/7.712/7.953/7.573m, still no full U goals in test. | Fixes a stall mechanism, not all timeouts. |
| [76–78](V78_RESULTS.md) | Bounded speed .48→.55 when additional gates permit: one new validation U goal, no independent test goal increase. | Stop speed tuning. |
| [79–81](V81_RESULTS.md) | Stress on frozen trackers: 24 new layouts; extreme v78 3/24, zero observed risky termination but 21 timeouts. | Diagnose sensing, not decrease margins. |
| [82–84](V84_RESULTS.md) | Max-range censoring: extreme 3/20→12/20; nominal 14/20 unchanged, zero observed risky termination. Same frozen extreme scan receipts: spurious clean-sentinel hits 9890→9, real hits retained. | Strong candidate under range-only stress. |
| [85–87](V87_RESULTS.md) | Independent replication: extreme 3/20→14/20, 11 wins/0 losses, nominal14/20 unchanged; with additional drift 1/20→2/20. | Range gain verified twice; localization limits arrival. |
| [88–90](V90_RESULTS.md) | Bounded scan registration: nominal drift 1/20→2/20, extreme drift 0/20→0/20; sparse geometry rejected 59–75% of non-initial matches. | Not promoted. |
| [91–93](V93_RESULTS.md) | Auxiliary dense virtual scan ablation. See complete native receipts and final outcome below. | See final decision. |

**Important distinctions:** The navigation successes above are static
flat-ground obstructed routes, not full rubble/gap rescue objectives.
The first three batches were native rubble intervention experiments,
not learning. The support perception experiments are static scene
measurements, not native dynamics or collision certificates. Correct
map-range behavior and safe termination do not establish safe real-world
operation. Additional dense virtual sensing is not a verified hardware
feature. No new default release.

### Reproducibility

Each linked results note documents matched controls, seeds, thresholds,
source and exact archived receipts. Full source and training code,
configuration, weights where actually trained, and data fingerprints
are versioned in the respective experiment branch. The final branch
contains each ancestor's evidence, plus SHA256SUMS.json. Geometry
known to the simulator was used only in offline feasibility/diagnostic
checks, not in runtime navigation or localization. Prior paper
inspiration and non-reproduction boundaries are specified per batch.

### Final ledger

48 research stages, 16 three-stage batches, 2,894 complete native
route attempts, 36,967,051 actual 2 ms native dynamics steps;
42 separate constant-command diagnostic probes, 105,000 native
steps, for 37,072,051 native steps excluding any demonstration
replays. 16,800 static frames, 50,400 corridor labels, 28,147,200
static ray casts and 5,180 measured training gradient updates.
v82–84 also recorded 4,885,632 rays already cast within its route
runs, not another execution count. v91–93 added 3,238,848 actual
auxiliary native rays within the routes; not extra dynamics steps.
The most repeatable improvement is **range-only navigation**:
independent extreme tests 3/20→12/20 and 3/20→14/20, nominal
14/20 retained in both. Across these two independent cohorts
6/40→26/40 (different fresh layout cohorts, not a single pooled
randomized study). All four groups have zero observed risky
terminations under the tested controller; no hardware assurance.
Dense registration removes the sparse-match rejection bottleneck
but still fails robust drift goals and loses two no-drift test
outcomes (same U across two domains); not promoted.

Recommended next work: (1) stop adding nearly identical threshold
sweeps; use a verified SLAM/odometry estimate and report physical
goal accuracy, (2) decouple the lower-level rubble/gap locomotion
benchmark from planar navigation, with robust feet/support/contact
teacher and full continuous-course success, (3) perform independent
simulation and actual hardware validation only when hardware and
safe deployment authority are available, (4) prepare an open
reproducible experimental release from the strongest candidates only
after a fresh matched gate, rather than silently merging research
branches. The present corpus supports an engineering benchmark
and failure mechanism study, not a completed rescue robot or
a claim of publishable novel policy learning.

A matched native U-course demonstration replay is available:
[38 s side-by-side MP4](../evidence/nav_v93_replay/matched_range_replay.mp4).
Frozen v78 38s timeout (3.622m remaining) vs v84 censor 37.18s
success (.349m remaining). Two actual replays, 37,590 native steps,
are separately counted; including these, total native compute
is 37,109,641 steps, not 2,896 independent route evaluations.
