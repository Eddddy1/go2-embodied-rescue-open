# v0.29 — warm-start progress-aware native correction

## Protocol and actual cache
Builds on v26b controllability checkpoint (historically 2/16 risk, strict0/16), not arbitrary ideal states. Shared actual on-policy cache from 16 new native normal-origin first-gap episodes (290700–290715, eight flat and eight original); no pose assignment after native time zero, only exact captured nonterminal snapshots restored for individual matched training futures. Both schedulers query precisely the same state pool, initialized identically, 48 attempts each, 800 AdamW updates each, 10/48 random uniform floor (20.83%). Same teacher options, positive-progress acceptance, historical anchor observations and replay base. New val/test seeds 290940–290951/290960–290975, no heldout optimization.

All 16 train onset ready, strict0, three falls /13 timeouts, mean progress .352m, 90 physical step pairs. Actual native preparation and on-policy rollouts 40,760 2ms substeps, 3,948 20ms controls. 916 real cache observations and exact integration snapshots; all failed-episode pool (timeouts included; no success). Measured primary categories tracking89, stall672, support-transition120, tilt35. Multi-tags tracking89/stall685/support376/tilt35/snag1; edge absent. The progress-aware scheduler explicitly samples *multi-tags*, not merely primary categories, using minimum two attempts per available tag (or one when only one exists) after uniform reserve; then Beta local usefulness/safety posterior, observed positive gain and exploration/deficit bonus. Baseline old v26 primary-category controllability scheduler has same 10 uniform floor, same candidate pool/queries and teacher criterion. The sole snag-tag cache was sampled by candidate but preguard abstained (also tilt/stall); no fabricated or forced unsafe snag/edge cases.

## Actual matched long-horizon teacher queries
From each admissible physical snapshot: 32 20ms controls for four futures (current learner, frozen reference, 50% reference blend, 25% reference blend). These are actual native closed-loop futures, not clipped generated ideal trajectories. Before any branch, v26 preguard rejects unsafe upright/edge/support/nonfoot/warning states. A teacher future must complete full horizon or strict success with v26 safety thresholds plus ≥60% two-foot-supported controls and no >3-control zero-support run. Positive advancement acceptance only if strict teacher success not learner, or actual dx≥.03m with gain≥.015m or prevents learner risk, while not regressing upright>.03 or measured step pairs>1. Choose best measured safe positive option by strict success/progress/pairs/support/edge. This is local teacher utility, not global certificate.

| Schedule | Queries | Preguard abstain | Any safe teacher query | Accepted positive queries | Actual accepted control labels | Native future substeps |
|---|---:|---:|---:|---:|---:|---:|
| Prior curriculum |48|3|43|13|408|57,400|
| Progress-aware |48|6|38|6|192|52,880|

96 attempts, 87 admitted ×4 actual native futures =348 branches, total **11,028 actual future controls /110,280 native 2ms substeps**. Prior accepted options reference9/blend50 two/blend25 two, candidate reference5/blend25 one. Mean measured positive-progress gain when accepted .0257m prior, .0522m candidate; candidate has fewer accepted examples, not simply more local successes. Multi-tag candidate selected tilt11 vs4 prior, stall29 vs23, support28 vs29, snag1 vs0, tracking6 vs9. Edge absent. Candidate preguard6 vs3, safe-no-gain32 vs30, no safe teacher4 vs2. Hard multi-tag coverage improved but admissible difficult correction availability remains limited.

Both models truly trained 800 updates, LR .00012, prior v26b initialization; shared trust anchor from 916 actual cached observation/prior-output pairs (30% loss), base replay labels (10%) and accepted correction samples (60%). This attempts to reduce forgetting; it is not a hard trust-region or safety guarantee. Anchor observations/actions hashes and numeric shards preserved. Equal updates/queries and actual identical on-policy source cache; distinct accepted examples and native substep counts due real guard/termination. No external model tensors.

## Independent strict completion
All arms ready on heldout; all attempted and conditional denominators coincide. First-gap strict requires actual v23 goal capture, slow upright body, yaw/pairs and 15-control stable dwell; timeouts not success. All arms fail strict0/12 val and0/16 test.

| Test arm | Strict/16 | Risk/16 | Timeout/16 | Mean progress m | Physical step pairs |
|---|---:|---:|---:|---:|---:|
| Initial v26b |0|3|13|.295|94|
| Prior curriculum |0|5|11|.360|53|
| Progress-aware |0|8|8|.370|123|

Validation risks initial3, prior2, candidate3; mean progress .299/.327/.369m. Candidate original validation .258m,34 pairs,3/6 risks vs initial .201m,37 pairs,3/6 risks; prior stalls original .084m,0 pairs,0 risks. Final candidate flat .440m,58 pairs,1/8 fall vs initial .283m,27 pairs,0 risk, prior .616m,50 pairs,3 risks. Candidate original .301m,65 pairs,7/8 risks (4 falls,3 clearance exits); initial .307m,67 pairs,3 falls; prior .103m,3 pairs,2 falls. Local progress and coverage changes do not improve strict completion and actual original-domain risk regresses sharply. **Both qualification gates fail; no promotion or claim of hardware/route safety.** v29b is a separately predeclared fixed reference-action blend diagnostic on different seeds, not a modified v29 test.

## Reproduce / artifacts
```bash
python -m training_public.terrain_progress_correction_v29 --mode train --output /tmp/v29_progress
python -m training_public.terrain_progress_correction_v29 --mode test --output /tmp/v29_progress
python -m training_public.terrain_controllability_pack_v26 --source /tmp/v29_progress --output /tmp/v29_pairs
python -m unittest discover -s tests -p test_terrain_progress_correction_v29.py -v
```
Numeric-only actual trained models `models/terrain_progress_{prior_curriculum,progress_aware}_v29.npz`, same v23/v20 256D observable→12 normalized absolute action loader. `evidence/progress_correction_v29/`: common shared cache outcome report and anchor NPZ, scheduler reports with exact selected integration snapshot/controller buffers and option-level outcomes, validation/test XZ. Raw original numeric future NPZ bytes (learner and all three teacher options with option enum, exact actual actions and state transitions, support measures) preserved in 29 checksum-verified byte-preserving ZIP shards each below900KB, index and member SHA256; preguard attempts have empty trajectories, retained. Full unqueried cache can be regenerated from actual initial model/seeds, not asserted cross-CPU bit-identical; selected snapshots exact. Same-machine replay must repeat exactly, fixed physical/discrete archive tolerances across machines. No hardware or default route modification.
