# Go2 Embodied Rescue | Reproducible MuJoCo Navigation

[中文](README.zh-CN.md) · [Results & failure analysis](docs/RESULTS.md) · [Architecture](docs/ARCHITECTURE.md) · [Asset licenses](docs/ASSETS.md)

Research code for quadruped navigation in disaster-response-inspired environments. This independent open release combines a project-owned navigation stack with a publicly licensed Unitree Go2 physics model and third-party PPO locomotion policy. The historical private research archive is not redistributed.

## v183 — native task-level closed-loop rescue harness (experimental)

- XR-Harness-inspired persistent native session, observed-block recovery, two spatially distinct RGB receipts, position report and actual safe return. 72 native executions / 1,273,850 physics steps, prior loop parity 4/4. Independent strict positive report+return 6/12→7/12 (blocked 2/4→3/4), strict negative 4/4 both, all 16 return per arm. Occluded 0/4 both; development one lost old success and two active-view variants not qualified. No default/hardware/RAP or full rubble-course claim. [Report](docs/V183_RESULTS.md) · [Actual paths and RGB](assets/rescue_mission_v183_paths.png).

## v180 — final guarded turning/translation qualification (experimental)

- [Overnight research synthesis: 75 phases, evidence and decisions](docs/OVERNIGHT_RESEARCH_20261228.md). Final batch 56 native executions / 721,290 2 ms steps. Flat paired arc qualification 8/8; held-out route goals 5/12→6/12 (U 2/8→3/8), no lost goals or observed unsafe events, but U median residual unchanged and one large regression. Limited research admission only, no default promotion. [Final phase report](docs/V180_RESULTS.md) · [Actual held-out paths](assets/nav_arc_v180_paths.png).

## v177 — native U-route time-budget and heading-cost diagnosis (experimental)

- 72 primary actual normal-origin attempts / 972,230 2 ms steps (56 navigation routes, 16 signed flat probes), plus 12 separately archived serialization preflight repeats. All eight development U routes were grid-feasible but physically timed out; first forward command 6.5–11.5s. Reverse probe fails minimum progress 0/8.
- Heading-aware A* reduces same-map planned objective 1,070/1,135 feasible held-out comparisons but original goal success stays 6/16→6/16, U0/8 both, six U residuals worsen. No promotion. [Report](docs/V177_RESULTS.md) · [Actual paths](assets/nav_heading_cost_v177_paths.png).

## v174 — independent virtual optical report qualification (experimental)

- 40 actual normal-origin simulations / 632,120 native steps, 7,617 RGB; 72 static groups / 216 RGB separate. Calibrated side≥12px, reprojection≤1px, border≥2px locked before test. Equal 2Hz cyclic reports 3→4/12 positive scenes, joint physical goal+report 2→3/12, no lost scene; conditional world XY P95 3.78→6.50cm, limited improvement not a default promotion.
- Independent 8 absent dynamic and 24 exposed static non-target boards: zero reports; small scene groups remain insufficient for hardware safety. Cyclic retained; causal revisit no calibrated benefit. [Report](docs/V174_RESULTS.md) · [Actual RGB examples](assets/rescue_marker_qualify_v174_examples.png).

## v171 — simulated virtual pan and spatial observation opportunity (experimental)

- 36 primary normal-origin runs / 572,650 physical substeps, 5,874 actual RGB renders; original/camera-augmentation traces and front-image hashes match in 8/8 development pairs. Independent 20 routes: front→equal-budget cyclic→3× view budget report 0→3→6/12 positive scenes, joint goal+report 0→2→5/12; 13/20 physical goals unchanged.
- 9/12 positive scenes have a feasible sampled static grid viewpoint, but only 3/12 locked static reports. Positive-only raw diagnostic exposes recall/precision tradeoffs, not authorization to loosen the gate. Virtual marker only; not a person detector or hardware rescue. [Report](docs/V171_RESULTS.md) · [Native examples](assets/rescue_marker_pan_v171_examples.png) · [Actual selected 2 Hz replay](assets/rescue_marker_pan_v171_replay.mp4).

## v168 — native moving-camera rescue-marker observation (experimental)

- 48 normal-origin MuJoCo attempts / 761,220 native physics substeps and 2,549 RGB renders. Matched original/visual/observer navigation and optical prototype/correction retain recorded physics, scan and command traces.
- Only 1/12 independent positive scenes reported a marker; 2/12 had a sufficiently visible full projection. 11/20 physical goals reached, zero joint goal+marker report among positive scenes. This is a coverage bottleneck, not a completed rescue task or hardware/person detection. [Report](docs/V168_RESULTS.md) · [Actual archived RGB examples](assets/rescue_marker_motion_v168_examples.png).

## v165 — simulated instrumented rescue marker (experimental)

- 92 independent static scene groups / 276 actual virtual RGB renders. On the locked test, full-resolution RGB reported 24/32 target-present scenes versus 7/32 with the existing 64×64 visual contract; all 8 occluded targets were missed. Camera-relative position p95 error 5.02 cm conditional on full-resolution reports; 0/24 negative scenes reported (including held-out lookalike stress, not proof of zero risk).
- A distinct task-level visual benchmark, **not victim identification**, navigation success, hardware validation or a changed default controller. [Full report](docs/V165_RESULTS.md) · [Actual native examples](assets/rescue_marker_v165_examples.png).

## v0.21 — independent complete navigation course to original goal (experimental)

- 250 actual normal-start native matched runs/1,274,347 physics substeps, five controller arms and five physical domains. Require stable capture at actual goal [3.6,0] after original two boxes; not a rescue mission.
- Test frozen1/30, v18 integrated3/30 (contact4→5); v19 direct step1/30, oscillator3/30 (contact4→9), distilled0/30. All strict gates fail.
- [Full results](docs/V21_RESULTS.md) · [Actual combined-stress heldout goal success](assets/terrain_goal_course_v21_demo.mp4).

## v0.20 — direct low-layer curriculum (experimental)

- Two independent direct joint-target PPO attempts, 18,432 actual native transitions; teacher-initialized branch additionally 2,803 actual labels and 1,800 BC updates.
- Both stopped at flat progression gate. Flat teacher12/12, BC/PPO0/12 all fall; PPO mean progress .196→.487m versus BC, not locomotion success. 300 heldout arms audited, no promotion.
- [Full report](docs/V20_RESULTS.md).

## v0.19 — verified isolated Cartesian footstep (experimental)

- 16 native train states, 64 actual successful profile branches, 102,960 physics substeps, 450 supervised updates (all labels profile1).
- Independent flat12/12 and unseen 2.6/4.0cm landing-pad12/12, frozen joint hold0/12; selected profile ties fixed analytic. Isolated low terrain only, no promotion.
- [Full report](docs/V19_RESULTS.md) · [Actual heldout pad replay](evidence/terrain_cartesian_step_demo_v19.mp4).

## v0.18 — independent physical-domain stress and live integration (experimental)

- 250 actual normal-start native route attempts, 1,442,204 physical substeps; five matched controller arms across nominal/friction/mass/strip/combined domains.
- Integrated test4/30 ties baseline4/30; contacts3→4, body exits12→14, no new successes; validation4→3/20. Numeric anomaly attempts separately retained; no promotion.
- [Complete results](docs/V18_RESULTS.md) · [retained test success replay, not an improvement claim](assets/terrain_domain_v18_demo.mp4).

## v0.17 — measured native snag release (experimental)

- 16 actual snag states from 7 distinct train seeds, 80 native branch trajectories, 95,014 physics substeps, 450 updates.
- Independent local-release trial success2/10→3/10 common eligible, but one new fall; validation ties heuristic. No promotion, not full route.
- [Full experiment](docs/V17_RESULTS.md) · [Exact paired validation replay](evidence/terrain_snag_release_demo_v17.mp4).

## v0.16 — supported single-foot phase initiation (experimental)

- 25 genuine support labels / 200 native branches / 176,000 physics steps; 1,000 supervised updates. Original-strip heldout strict step success remains 0/14.
- Explicit support-weight-transfer diagnostic: test mean lift .00237→.03154m and unload0→1/4; full step0/10, new body exit. No promotion.
- [Full experiments](docs/V16_RESULTS.md).

## v0.15 — native Cartesian foot residual training (experimental)

- Exact retrospective v14 stall diagnosis: commanded .376–.416m/s, actual .0068–.0120m/s, negligible torque saturation; foot snag and ineffective step initiation are distinct.
- 18,432 native PPO controls; first-gap test2/12 remains unchanged. Second-gap 222 native teacher labels/1,200 updates; student test0/12, heuristic0→2/12 but new exits. Guarded residual fails strict gate. No default promotion.
- [Full evidence](docs/V15_RESULTS.md) · [Actual heldout two-gap heuristic replay](assets/terrain_foot_branch_v15_demo.mp4) · [Actual PPO validation first-gap replay](evidence/terrain_foot_gap_demo_v15.mp4).

## v0.14 — continuous two-gap passage and full-duration disturbance (experimental)

- Same native normal-start first-gap prefix; envelope feedback continuation improves independent two-box completion 0/12→3/12 (one fixed, two irregular), with body exits 8→3 and contacts 1→2. Strict gate fails; no default change.
- First-gap tracking improves dynamic entry capture but strict test remains 1/12 and risk regresses.
- Full fixed-duration disturbance: 144 native training branches, 345,600 substeps, 450 updates; heldout common-valid 0/23 strict, no promotion. Contact numerical anomaly audited with all-attempt evidence.
- [Full evidence](docs/V14_RESULTS.md) · [Exact native two-gap irregular test replay](assets/terrain_supported_continuation_v14_demo.mp4).

## v0.13 — original first gap from normal origin (experimental)

- Independent matched original first-gap test: v12 0/8 → analytic sideways approach 4/8, but one contact/two body clearance exits. Mean final X .452→1.670m; no global promotion.
- Second gap initial geometry penetration audit, corrected initial pose and 480 native label/1,000 update student: all test arms 0/16; risk gates failed.
- Earlier measured fall-trigger intervention: 48 train-only labels, 288 native branches, 60,229 control steps, 450 updates; trigger-origin test2→6/22 but validation3→2/14; no promotion, negative0/12.
- [Full evidence](docs/V13_RESULTS.md) · [Actual first-gap test replay from normal reset](assets/terrain_crab_v13_demo.mp4).

## v0.12 — restricted precision arrival, physical gap probes, learned braking (experimental)

- Native predictive arrival teacher and imitation student: 533 labels, 1,500 updates; wide-domain risk gate fails. Fresh restricted .345–.395m teacher 11/20→18/20, 6.74→2.87cm error with zero falls/exits, both gates pass.
- Original route 52 trials, contacts on independent test 4→0/8 but all0/8 complete. Actual-pose replan0/6. Original isolated gap entry probe 5/8 first obstacle and 0/8 second, not route success.
- New native contact BC/DAgger: 557 labels, 49,538 actual controls and 1,080 supervised updates; both peak gates fail.
- [Full results](docs/V12_RESULTS.md) · [Exact isolated first-gap replay](assets/terrain_gap_v12_demo.mp4).

## v0.11 — learned turn primitives and contact-aware braking (experimental)

- Native response MLP (1,064 windows, 1,800 updates): fresh endpoint prediction error 4.12→0.81cm. Turn-only adapter passes fresh isolated gates, 19/24→23/24, turning 4/8→8/8. Continuous turn-straight-brake 6/12→12/12.
- Original unchanged obstacle route 0/8 both arms; mean final X .633→.951m, neither falls/exits, candidate one contact. No route promotion.
- Native contact braking 34 controller candidates, 142,120 controls; early actuator torque mean negative peak1.043→.990m but strict success11/24 unchanged, negative0/12.
- [Full experimental results](docs/V11_RESULTS.md) · [Actual heldout turn replay](assets/terrain_turn_v11_demo.mp4).

## v0.10 — experimental body envelope and recovery diagnostics

- New native 0.4 s collision-AABB envelope MLP: 836 windows, 120 simulated episodes, 1,200 fit updates; nominal safe query admission 1,982→2,477 at 0/86 unsafe admissions. Shifted command gate fails.
- Unchanged obstacle geometry: 64 native disturbed runs +12 separate undisturbed runs. Known-map obstacle contacts 5→0/6 but exits 1→4 and success 0/6; no-push also 0/6.
- Two early-phase recovery searches: 242,212 actual control steps; strict gates fail. Faster upright does not arrest lateral translation. No replacement of defaults.
- [Full results](docs/V10_RESULTS.md) · [Envelope figure](evidence/terrain_envelope_v10.svg). **Experimental branch only.**

## v0.9 — peak and physical-obstacle experiments (no promotion)

- Actual GitHub-hosted native CEM search: 192 candidate rollouts, 25,381 control updates, 44 fresh dynamic-fall attempts. Peak-constrained test 9/19 unchanged; v08 terminal-only 15/19. Negative-direction peak gate fails.
- Actual 42 paired obstacle-route trials: each arm 0/6 fresh test completion; contacts 5/6→3/6 for map/range, but exits 0→3/6. No default change.
- [Results and full receipts](docs/V09_RESULTS.md) · [Protocol](docs/V09_EXPERIMENT_PROTOCOL.md).

## v0.8 — terminal-bounded recovery and actual-state replanning

- Refined native recovery composition (upright → recenter → ramped stable stance): fresh strict terminal recovery **19/39→28/39** and validation11/23→21/23, both direction/family gates pass. Negative-force 9/20 vs0/20; **all20 still exceed .65m at peak**, later recenter. Not pathwise safety or real robot.
- Separate actual continuous route replan test4/12→6/12, exits1→0; validation fixed falls regress, research only. Live combination with terminal recenter on new paired cohort4/8→3/8; no global promotion.
- Native terrain-gait GRU adaptation: 4,333 training labels, 1,600 supervised updates, test18/24→21/24 (BC), validation gate fails. Actual bounded residual PPO 65,536 steps fails validation. All failures retained.
- [v0.8 results](docs/V08_RESULTS.md) · [Recovery composition](docs/terrain_dynamic_recenter_v08_model_card.md) · [Selected continuous route replay](assets/terrain_route_replan_v08_demo.mp4) · [Data](datasets/README.md) · [Models](models/README.md).

![Selected actual state replanning route replay](assets/terrain_route_replan_v08_poster.png)

## v0.7 — actual dynamic fall recovery and continuous route

- **Continuous multi-waypoint recovery: 9/24 complete routes vs 0/24 without recovery** on two independently fixed perturbation cohorts; 18/27 detected falls regain stable stance. One native 4-goal successful replay takes 9.34 s. No physics reset between fall and navigation; route uses ideal pose and known waypoints.
- 176 native walking/falling attempts, 168 eligible; actual integration states released in compact shards. Dynamic BC/DAgger continuation uses 14,351 teacher labels and 2,695 updates. Independent strict recovery 18/39 (38/39 upright, negative-force cases exceed displacement); unchanged v0.6 selected. Teacher mirroring 23/40 but directional regression.
- Broader 200-run terrain stress: combination26/40, decoupled23/40, original frozen7/40; all strict risk gates fail. Separate GRU/terrain gait bridge and feedback 96 paired routes + calibration/test; no automatic default replacement.
- [Complete v0.7 results](docs/V07_RESULTS.md) · [Dynamic fall data](evidence/dynamic_fall_v07_data) · [Native continuous route replay](assets/terrain_route_recovery_v07_demo.mp4) · [Checkpoints](models/README.md).

![Selected native continuous route recovery example](assets/terrain_route_recovery_v07_poster.png)

## v0.6 — native recovery student and matched terrain ablations

- **Native random-init recovery student: 24/24 fresh complete side-roll recoveries** (left/right and flat/strip 12/12 each), vs same-PD direct 0/24. 14,080 native teacher action labels, 3,300 BC updates. Frozen external plain PPO comparator also 24/24; further native staged independent PPO 0/24, not blended with the student result.
- Six same-seed terrain arms on independent 15 cases: frozen 4/15, measured terrain reference 6/15, decoupled guidance **15/15 with zero falls/exits**, residual only 8/15, combination 13/15, new contact-aware PPO 12/15 with a fixed exit. Small-cohort finding; frozen default stays unchanged.
- Exact old-failure replays: 15 original runs + eight common-state branches, 7,341 contact samples. New independent recovery-to-gait experiment: equal initial recovery 16/16, resume 4/16→9/16 with terrain-scan gait; not full rescue navigation.
- [v0.6 complete results](docs/V06_RESULTS.md) · [Student model card](docs/terrain_getup_student_v06_model_card.md) · [Paired student simulation replay](assets/terrain_getup_student_v06_demo.mp4) · [Models](models/README.md).

![Native student side-roll recovery versus same-PD direct stand](assets/terrain_getup_student_v06_poster.png)

## v0.5 — risk-aware terrain tracking and posture recovery

- New bounded neural joint residual: **24,576 PPO transitions**, matched test completion 6/18→15/18 against frozen and 10/18→15/18 against terrain reference; irregular 2/6→5/6 against reference. Mean cross-track error .1720→.1226 m. Strict risk gate fails; no promotion.
- Independent decoupled yaw/lateral guidance calibration: 108 actual native runs; validation 11/12, no falls or exits; fresh test 12/18→14/18 vs terrain reference, exits 3→0, but fixed fall 0→1. Retain frozen default.
- New posture recovery benchmark: 1,424 CEM training rollouts and 24,576 recovery PPO transitions. All tested candidates fail full side recovery (0/64 distinct candidate side trials); no hardware claim.
- [v0.5 detailed results](docs/V05_RESULTS.md) · [Models](models/README.md) · [Selected paired replay](assets/terrain_guidance_v05_demo.mp4) · [Raw receipts](evidence/).

![Selected paired irregular-terrain replay](assets/terrain_guidance_v05_poster.png)

## v0.4 — terrain locomotion, contact diagnosis and full-actor transfer

- Replayed 24 actual baseline failure cases at 50 Hz: stalls correlate with loaded non-foot strip contact and little sustained slip; falls with high loaded-foot slip and non-foot force.
- New pinned 235D terrain-scan locomotion reference under a shared course follower: paired completion 9/24→15/24, falls 6→2, irregular success 1/8→5/8; exits increase, not promoted.
- New contact/ray joint-space, Cartesian foot-space, and direct full-actor PPO: **92,160 actual simulator PPO steps**. Foot-space completion 2/18→7/18 and non-foot load 28.07→10.14 N; falls increase. Warm-start direct full actor 2/18→8/18, falls 8→2 but exits 0→7; scratch distillation failed. Retain the frozen default.
- [v0.4 complete report](docs/V04_RESULTS.md) · [6 numeric checkpoints](models/README.md) · [50 Hz traces](evidence/terrain_v04_contact_traces.csv.gz) · [Dataset registry](datasets/README.md) · [Native terrain replay](assets/terrain_v04_demo.mp4).

![Native irregular terrain reference](assets/terrain_v04_poster.png)

## v0.3 — broader navigation and explicit risk gates

- **Learned high-level GRU reaches 40/40** over three fresh paired protocols (rotated/multi-barrier 24/24, strong range noise 8/8, previous-family retention 8/8), versus prior v0.2 BC 37/40 and correction 39/40. All use the same frozen public low-level PPO; rule teacher 40/40.
- Dual-view near-ground simulated depth lowers aggregate noisy/occluded unsafe false-support **2.98%→1.49%** on matched fresh simulated poses; stress recall 45.57%→39.86%, worst scene 2.91%, naive Wilson upper 2.53%, so not a certified gate.
- 369 native terrain calibration/validation trials; independent risk constraints reject unsafe residual updates, irregular-course traversal remains unresolved. No candidate promoted to default.
- Lossless new native data shards and a fix for repeated NPZ decompression/memory amplification. [v0.3 report](docs/V03_RESULTS.md) · [Model checkpoints](models/README.md) · [Dataset registry](datasets/README.md) · [Actual replay](assets/nav_v03_demo.mp4).

![v0.3 rotated obstacle navigation](assets/nav_v03_poster.png)

## v0.2 — direct learned navigation and deeper sensing

**Direct learned high-level navigation improves from 0/18 to 17/18 on the same fresh native physics trials**, with 6/6 additional noisy-sensor trials. v0.2 regresses continuous body velocity commands from range rays, estimated target bearing and recurrence; no teacher, global map, rule steering or obstacle mask is used at high level at evaluation. The public frozen PPO locomotion backend remains separate; the heuristic comparator reaches 18/18.

Measured near-ground support depth and regularization raise held-out recall (same fresh nominal data: 64.49%→88.82%, stress: 42.28%→68.64%); stress false support remains 3.08%. Anticipatory terrain speed adjustment raises mixed held-out completion 7/16→10/16, but falls increase 3→4, so the frozen baseline remains the default. Earlier unsuccessful residual/restart experiments are retained.

[Second-stage results / failures](docs/V02_RESULTS.md) · [Model checkpoints](models/README.md) · [Dataset registry](datasets/README.md) · [Native navigation replay](assets/nav_v02_demo.mp4)

![v0.2 direct learned navigation](assets/nav_v02_poster.png)

## v0.1 — learned navigation, terrain and support

Newly trained models and measured experiments: **18/18 hybrid navigation trials (9/9 unseen layouts), 0/18 raw GRU**. The map-free hybrid also relies on deterministic ray avoidance and goal tracking; the heuristic matches success. 2,592 native support snapshots plus 576 fresh test frames; calibrated unsafe false acceptance 11/502, but safe recall only 7.22%. Corrected terrain residual fixed-course success 2/6→4/6, mixed success unchanged at 8/12 and falls increased. These are simulation results, not deployment claims.

[Full results and failure analysis](docs/V01_RESULTS.md) · [Download eight checkpoints](models/README.md) · [Dataset registry](datasets/README.md) · [Native simulation replay](assets/nav_v01_demo.mp4)

![Held-out hybrid navigation](assets/nav_v01_poster.png)

## Training and paper-based methods

The project now includes original competition research implementations and a separately executable public-training pipeline: RGB/LiDAR geometry-supervised perception, GRU behavioral cloning, DAgger-style correction, residual PPO, Net2Net visual expansion, compact recurrent/ONNX deployment, and GIoU target adaptation. [Training methods, commands, literature and actual smoke results](docs/RESEARCH_TRAINING.md).

The new public training run collected **465 native MuJoCo RGB frames**, ran 200 perception updates, 100 GRU updates, and 2,048 residual-PPO environment steps. Offline and failure metrics are reported separately; the original private weights and competition assets are not redistributed.

## Results

| Native MuJoCo benchmark | Direct goal control | A* + waypoint tracking |
|---|---:|---:|
| 4 layouts × 3 seeds | 3/12 (25%) | **9/12 (75%)** |
| Barrier / slalom contacts | 6/6 | **0/6** |
| Rubble strip traversals | 0/3 | 0/3 |

The comparisons use the same public PPO actor, physics engine, seed perturbations and evaluation criteria. A* uses known obstacle geometry and simulator-measured pose: this is an **oracle-map baseline**, not sensor-only navigation. Rubble traversal and real-robot validation remain unresolved.

[Watch the actual MuJoCo demo: successful detour and failed rubble traversal](assets/demo.mp4)

![Native MuJoCo detour demonstration](assets/demo_poster.png)

[Offline synthetic A* planning illustration](assets/navigation_demo.svg)

- 27/27 offline unit tests on the independent observed-map A*/DWA implementation.
- 24 actual physics rollouts, raw metrics and failure analysis: [evidence](evidence/results.json).
- Independent, procedural MuJoCo layouts: open floor, single barrier, slalom, low rubble strips.
- Reproducible third-party assets via immutable URLs and SHA-256 verification.

## Quick start

Python 3.12; tested with MuJoCo 3.3.7, ONNX Runtime 1.23.2 and NumPy 2.3.5. Requires Git for the initial asset retrieval. No GPU, ROS, competition resources or physical robot required. Internet access is needed for the first 29 MB asset download.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-sim.txt
python -m unittest discover -s tests -p "test_astar_dwa_navigation.py" -v
python -m unittest discover -s tests -p "test_real_robot*.py" -v
python -m benchmark.fetch_assets
python -m benchmark.physics_benchmark --scenes open --methods astar --seeds 11
python -m benchmark.physics_benchmark --output benchmark_runs/results.json
```

To regenerate a simulation clip (requires FFmpeg and working offscreen OpenGL; Linux example):

```bash
MUJOCO_GL=egl python -m benchmark.physics_benchmark --scenes detour --methods astar --seeds 11 --output benchmark_runs/detour.json --video benchmark_runs/detour.mp4
```

The offline A*/DWA example remains separate: `python -m examples.synthetic_navigation`.

## Architecture

```text
Known-layout map + simulator pose
              │
        A* global path
              │
     body velocity tracker
              │
    public 45-input PPO actor
              │
  named joint PD → MuJoCo torque → physics
              │
     contact, fall, goal evaluator
```

The extracted observed-map A*/DWA code also implements scan validation, conservative occupancy/terrain classification, rotated footprint and braking-tail checks, and offline command freshness guards. It is an independent development baseline rather than the controller used in the above physics results.

## Scope and next steps

- Replace oracle maps and exact poses with sensor-based map/localization estimates.
- Add terrain-aware perception and locomotion recovery, then evaluate on more layouts and held-out terrain.
- Train and compare a project-owned policy; the original private checkpoint is not part of this release.
- Validate the real robot separately under supervised safety procedures. This code has no DDS or actuator-network output.

## License

Project-owned code, layouts, documentation and evaluation outputs: [Apache-2.0](LICENSE). Upstream robot model and PPO actor keep their BSD-3-Clause terms, source and attribution, downloaded from pinned upstream revisions. See [NOTICE](NOTICE), [asset provenance](docs/ASSETS.md) and [license file](licenses/UNITREE_GO2_BSD-3-Clause.txt). This release is not endorsed by Unitree or the upstream policy author.

### v0.22 — continuous native motion references (experimental)
MimicNow-inspired geometry projection and six consecutive physical steps, no resets between steps. Both variants completed 11/16 held-out attempts; the original narrow rubble placement never reached physical readiness. No promotion. [Results](docs/V22_RESULTS.md) · [Actual held-out pad replay](evidence/mimic_sequence_v22/continuous_pad_demo.mp4).

### v0.23 — carried failure-state correction (experimental)
Two actual closed-loop corrective learning rounds, 160 exact native-state branches; Thompson sampling yields 76/80 safe corrections versus uniform 61/80. Locked test risks 9/16 vs 16/16, strict success 0/16 in both, no promotion. [Results](docs/V23_RESULTS.md) · [Model card](docs/MODEL_CARD_TERRAIN_FAILURE_CACHE_V23.md).

### v0.24 — contact-aware world screening and independent course (experimental)
100 native recorded courses and 30 matched sequence-adapter trials. The offline combined world+geometry rank catches 40/42 unsafe held-out windows vs 38/42 for current geometry, but world-only recall is 20/42 and xy prediction loses to persistence. No online intervention or default promotion. [Results](docs/V24_RESULTS.md) · [Model card](docs/MODEL_CARD_TERRAIN_WORLD_SCREEN_V24.md) · [Actual held-out contact failure replay](assets/terrain_world_screen_failure_v24.mp4).

### v0.25 — physics-structured residual world model (experimental)
Train on v24 training archive only; fresh 20 native courses and 172 matched action-response pairs. Fresh 8-step xy MAE .00377m vs .00578m constant-velocity and .05313m v24. One loaded-foot response bin remains worse than v24; strict response gate fails, no policy optimization or promotion. [Results](docs/V25_RESULTS.md) · [Model card](docs/MODEL_CARD_TERRAIN_RESIDUAL_WORLD_V25.md).

### v0.26 — controllability-aware difficult-state correction (experimental)
Matched native corrective branches: v26a 26/80 useful vs uniform18 and Thompson19. Supplementary v26b historical initialization reduces fresh test risks10/16→2/16 with 63→86 physical step pairs, but all strict0/16 and 14 candidate timeouts. No promotion. [v26a report](docs/V26_RESULTS.md) · [v26b report](docs/V26B_RESULTS.md) · [Model card](docs/MODEL_CARD_TERRAIN_CONTROLLABILITY_V26.md).

### v0.27 — native corridor-envelope and lane-change ablation (experimental)
120 matched normal-start courses, 644,416 physics substeps. Lower guard test2/20 vs baseline/v18 1/20, but introduces two falls; wider upper crossover test4/7 first-gap handoffs transfer, full success1/20. No promotion. [Results](docs/V27_RESULTS.md) · [Lower selected actual success](assets/terrain_corridor_lower_v27.mp4) · [Upper actual lane-change replay](assets/terrain_corridor_upper_v27.mp4).

### v0.28 — actual contact-transition response identification (experimental)
Train balanced 240 native +/- action pairs; fresh 240 matched pairs with 100% response directions, all four 4/8-step response MAE bins improve v24/v25, including loaded-foot response. State retention 8-step xy .004320m vs .004100m v25 (+5.36%, >5% predefined); overall gate fails. No actor BPTT or promotion. [Results](docs/V28_RESULTS.md) · [Model card](docs/MODEL_CARD_TERRAIN_RESPONSE_WORLD_V28.md).

### v0.29 — progress-aware correction and fixed reference blend (experimental)
Warm-start historical v26b. 96 real queries, 11,028 recorded native controls / 110,280 substeps; progress-aware correction doubles mean accepted local gain (.026→.052m) but test risk8/16 vs prior5/16, strict0. Fixed α=.15 blend selected on development only reduces independent test risk to1/16, 15 timeouts, strict0; no separately trained residual and no promotion. [Learning report](docs/V29_RESULTS.md) · [Blend report](docs/V29B_RESULTS.md) · [Model card](docs/MODEL_CARD_TERRAIN_PROGRESS_CORRECTION_V29.md).

### v0.30 — selective first-gap feedback and actual continuation (experimental)
60 first-only dev attempts and 180 full native validation/test courses (including validation-motivated continuation ablation), 1,199,793 physics substeps in total. First passage independent 10/20 ties baseline; full test 6/20 vs baseline4/20 and v27 lower5/20, with new fall/numeric regressions. No promotion. [Results](docs/V30_RESULTS.md) · [Selected first-gap rescue and baseline continuation](assets/terrain_first_gap_reacquire_v30.mp4) · [Selected lower feedback success](assets/terrain_first_gap_feedback_v30.mp4).

### v0.31 — jointly retained physics state and action response (experimental)
Matched 480 updates/head on v24/v28 train only; fresh 20 native courses and 240 matched action pairs. Both heads pass unchanged state, strict action-response and native pair risk gates. Joint 8-step xy .003484m vs v25 .003785m; loaded/swing response improves v25/v24. Qualified for offline known-action dynamics prediction only, no actor BPTT/default/risk-screen promotion. [Results](docs/V31_RESULTS.md) · [Model card](docs/MODEL_CARD_TERRAIN_JOINT_WORLD_V31.md).

### v0.32 — successful native trajectory learning (experimental)
45 actual fresh train courses, 22 first-passage references (8 layouts), 7 full-goal reference episodes (3 layouts), 5,857 measured moving first-command labels; 1,000 updates of bounded high-level scalar selector. Independent test first5/10 vs baseline4, reacquire5; every arm goal1/10, sole learned-arm goal used no learned intervention, test falls1. No promotion. [Results](docs/V32_RESULTS.md) · [Model card](docs/MODEL_CARD_TERRAIN_SUCCESS_SELECTOR_V32.md) · [Actual learned first-pass / second-timeout replay](evidence/success_selector_v32/active_first_pass_demo.mp4).

### v0.33 — terminal capture and independent native selector integration (experimental)
40 first-only development and150 full-route native attempts, 995,650 physical substeps, all numerically valid. Fresh matched test first/goal baseline7/0, v30 7/1, anticipatory9/2, frozen v32 + v27 lower continuation 10/3 (20 attempts each). Three actual full goal successes all with nonzero learned scalar controls; validation and domain nonregression gates fail, no promotion. [Results](docs/V33_RESULTS.md) · [Actual learned mass-high success](assets/terrain_success_selector_mass_v33.mp4) · [Actual learned combined-domain success](assets/terrain_success_selector_combined_v33.mp4).

### v0.34 — offline known-action candidate plan screening (experimental)
32 fresh normal-origin native courses, 909 actual branches, 228,697 physical substeps. Frozen v31 reduces locked primary progress regret vs v25 (.000900 vs .001311m), but primary has no mixed-risk groups and targeted supplemental only one mixed group; all comparators pick unsafe there. Weak offline non-regression gate is not risk discrimination or online control admission. No new weights or promotion. [Results](docs/V34_RESULTS.md).

### v0.35 — measured slip-context profile selection (experimental)
108 native training attempts; 24 strict first-pass references and 10 distinct preference labels. Frozen selector test first/goal 8/14 and 4/14 ties v32, low-friction goal 3/6 each; one actual active learned full goal, but contacts and numerical eligibility regress. No promotion. [Results](docs/V35_RESULTS.md) · [Model Card](docs/MODEL_CARD_TERRAIN_SLIP_SELECTOR_V35.md) · [Selected actual simulation replay](evidence/slip_selector_v35/active_low_friction_goal_demo.mp4).

### v0.36 — conditional clearance reserve and slip-aware full-course evaluation (experimental)
338 native attempts, 1,707,519 2-ms physics substeps including pilot and supplemental frozen selector. Locked low-friction goals baseline 2/12, v32 0/12, reserve 1/12, slip 2/12, frozen v35 0/12. Analytic variants reduce some exits but increase falls; frozen v35 has no active-profile test goal. No promotion. [Results](docs/V36_RESULTS.md) · [Selected actual simulation success](evidence/low_friction_reserve_v36/active_inward_slip_demo.mp4).

### v0.37 — measured second-obstacle handoff and recovery (experimental)
240 matched normal-origin courses, 1,294,629 native physics steps. Locked first/goal v32 8/24 and 2/24; terminal and recovery tie, adaptive 1 goal. Six real reverse/retry attempts on three test routes all end in second-stage timeout; no policy promotion. [Results](docs/V37_RESULTS.md) · [Actual recovery failure replay](evidence/second_handoff_v37/recovery_timeout_demo.mp4).

### v0.38 — learned second-stage counterfactual risk ranking (experimental)
72 parent courses, 1,782 native action branches, 582,923 physical steps; 7/4/5 mixed-risk train/validation/test groups. Action-conditioned and state-only MLPs each 1,200 matched updates, no simulator condition inputs to learned models. Test action model safe choices3/5 ties v31 but useful0 vs1 and worse risk recall/regret; no screening qualification or online promotion. [Results](docs/V38_RESULTS.md) · [Model card](docs/MODEL_CARD_TERRAIN_BRANCH_RANKER_V38.md).

### v0.39 — independent first/second-stage integration (experimental)
252 native courses, 1,430,309 physics steps. Test full goals baseline3/28, v32 and inward-slip2/28 each, terminal/v32-recovery/slip-recovery3/28 each. Low-friction second-goal counts 1/2/2/2/2/1 of12. One genuine active reverse/retry case completes combined perturbation test, but baseline also succeeded; risk and domain gates fail. v38 not used online. [Results](docs/V39_RESULTS.md) · [Actual active recovery simulation](evidence/second_integration_v39/active_recovery_demo.mp4).

### v0.40 — native contact-supported second-strip foot release (experimental)
144 native courses / 745,866 physics steps. Both analytic profiles achieved one strict actual lift/reach/recontact/dwell on the same genuine training snag; conservative profile cleared the strip rear but timed out. Locked validation 2→3/12 goals vs old reverse; test 2→2/24, exits 15→16, zero strict local steps on locked cohorts. No promotion. [Results](docs/V40_RESULTS.md) · [Actual training local-step / course-timeout replay](evidence/contact_release_v40/train_step_course_timeout_demo.mp4).

### v0.41 — measured contact-history / action-conditioned risk ranker (experimental)
92 native parent courses, 3,267 actual branch plans, 966,877 physics steps. Two 1,600-update models use measured history and action sequences, with auxiliary future support/contact/tracking predictions versus matched direct-risk ablation. Test mixed-risk safe choices contact5/5, direct3/5, v38 4/5, frozen v31 5/5; contact risk recall .421 versus v31 .526; validation's only mixed group defeats all models. Trivial contact persistence remains competitive. No qualification or online use. [Model card and results](docs/MODEL_CARD_TERRAIN_CONTACT_RANKER_V41.md).

### v0.42 — second-stage bounded joint tracking lead (experimental)
99 native routes, 571,598 physics steps; same v32 prefix and v37 second/goal recovery. Test full goal control5/20, stall-lead4/20, near-lead2/20; low-friction2/8,2/8,0/8. Modest nominal tracking RMS decrease does not translate to route robustness. One numeric-valid mass-high paired case reaches goal with 77 real lead controls; both alternatives regress overall. No promotion. [Report](docs/V42_RESULTS.md) · [Actual selected common-valid paired success](evidence/tracking_lead_v42/active_tracking_valid_pair.mp4).

### Experimental v43–45: native PREPARE diagnosis and falsification

[Failure audit](docs/V43_RESULTS.md) · [Fresh calibration](docs/V44_RESULTS.md) ·
[Independent full-course results](docs/V45_RESULTS.md).
187 native courses / 1,098,616 physics substeps, exact replay of seven
previous intervention paths. Neither new preparation controller produced a
strict local step in fresh runs; locked goal success was 3/24 vs 5/24 with
the reverse-recovery comparator. Experimental only; default unchanged.

### Experimental v46–48: support-foot replant before release

[Geometry audit](docs/V46_RESULTS.md) · [Fresh calibration](docs/V47_RESULTS.md) ·
[Locked route results](docs/V48_RESULTS.md).
234 native routes / 1,349,130 steps. Fresh active replant achieves physical
three-foot load at its final control but retains 81.42 N nonfoot load and
times out; no strict replant or route promotion.

### Experimental v49–51: pre-snag contact-aware stepping

[Approach audit](docs/V49_RESULTS.md) · [Development](docs/V50_RESULTS.md) ·
[Locked tests](docs/V51_RESULTS.md). 180 routes / 994,327 native substeps.
Early strict step succeeds locally on two development and one independent
test case, but the independent test case later contacts a tall obstacle;
no full-course gain, no promotion.

### Experimental v52–54: post-step continuous handoff

[Transient audit](docs/V52_RESULTS.md) · [Calibration](docs/V53_RESULTS.md) ·
[Locked test](docs/V54_RESULTS.md). 288 routes / 1,460,424 substeps.
One active held-out handoff lowers joint-target and speed transients but
still contacts a tall obstacle; stop this family, no default promotion.

### Experimental v55–57: dual-view uncertainty support perception

[New scene data](docs/V55_RESULTS.md) · [Matched training](docs/V56_RESULTS.md) ·
[Locked results](docs/V57_RESULTS.md). 6,000 static native frames, 18,000
corridor labels; two actual 1,295-update models. New measured disagreement
features improve extreme recall but sacrifice nominal/stress coverage and
fail the worst-scene risk gate. Neither checkpoint is promoted.

### Experimental v97–99: actuator tracking and capability retention

[Gain diagnostic](docs/V97_RESULTS.md) · [Blind lead](docs/V98_RESULTS.md) ·
[Locked full course](docs/V99_RESULTS.md). 300 native attempts, 1,162,968
2 ms steps; 144 full original-course attempts. The oracle shows limited gain
at 0.85 Kp; blind tracking lead gives no degraded-gain full goals and loses
all three originally successful nominal pairs. No default promotion.

### Experimental v100–102: flat qualification and first-gap diagnosis

[Flat qualification](docs/V100_RESULTS.md) · [Pre-contact ablation](docs/V101_RESULTS.md) · [Locked stage audit](docs/V102_RESULTS.md).
162 attempts / 745,185 native physics steps. Flat stopped capture qualifies;
full goal 4/32 vs 4/32 and first pass 13/32 vs 13/32. 14/17 valid first
failures stop during actual first-box overlap, not before entry. No promotion.
