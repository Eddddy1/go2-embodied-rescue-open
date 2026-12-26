# v0.32 — actual successful native trajectory learning, high-level selector

## Scope and protocol
Shift from failed direct joint BC to a bounded scalar high-level envelope-feedback selector around the unchanged pinned rough-reference gait. No external datasets or new pretrained tensors. Normal-origin full-course rollouts on fresh train seeds across nominal, low friction, mass high, strip high, combined domains: 15 distinct seeds (320700–320782, 3/domain), three first-prefix experts on exactly matched initial scene/domain, all use unchanged v21 baseline second/goal continuation: original v21 baseline, v30 measured first feedback, and v30 first reacquire. This isolates first-prefix learning; v30 previous published heldout seeds/results not used as data. No root pose assignment, reset or force injection during live course. Every attempted run retained; goal requires both obstacles and original 15-control stable capture.

Native instrumented capture saves full continuous pre/post integration-state chain, actual 3D local command, frozen reference mapped action, actual clipped absolute joint target, final motor control, per-leg foot/contact measurement, aggregate nonfoot, phase and actual 2ms substep count. Captured control samples remain actual native trajectories, no pose synthesis. Reference eligibility requires strict first passage and numerically valid whole attempt; full-course successes explicitly flagged and weighted twice per episode in training. First-pass-only trajectories retain actual later failure; model learns only eligible first-traverse commands, not later failure trajectories or second-gap commands. Failed first-passage attempts retain native course outcome, scene/seed, physical counters and sampled trace/digests for regeneration, not imitation labels. Full actor inference and actuation still use native v21 reference, not a new direct policy.

## Actual training data and model
45 attempted real train courses, 247,531 2ms substeps /24,766 control samples captured in memory, numeric valid45. Baseline 7/15 first, 1/15 entire goal; feedback7/15 first,3/15 goal; reacquire8/15 first,3/15 goal. Thus 22 first-passage eligible references across **8 distinct seeds**; 7 eligible entire-goal reference episodes across **3 distinct seeds**, repeated same-seed expert outcomes not independent. 16,595 actual retained control transitions /165,914 native substeps; full-goal reference subset 55,470 native substeps. By domain first-pass references nominal9, low_friction3, strip_high6, combined4, mass_high0; full goal nominal2, low_friction3, combined2. The missing mass-high success domain is real coverage limitation, not invented data.

Training labels derive actual measured high-level envelope mixing from the existing v30 command family: commanded world vx=.42−.06α, clipped α∈[0,1], only first-traverse moving controls within that family, excluding approach/reacquire hold/terminal stop/different phase. 5,857 actual labels, 240 α>.01 (4.10%); mean α .01676. Model 20D measured body/foot/envelope feature→bounded scalar alpha. 1,000 actual AdamW updates with seeded initial network, episode-balanced sampling (full-goal episodes weighted 2), positive-alpha weighted squared loss. Numeric NPZ sigmoid MLP; output only a scalar, applied in existing v30 envelope blend; unchanged original approach, robust reacquire admission, first rear clearance, dwell, and native 2ms collision/edge/fall/numerical checks. Outside margin .11 α=0 (base); OOD or nonfinite model score falls back to analytic rule; margin<.04 uses analytic floor. These are bounded heuristic fallbacks, not proof of safety. No additional DAgger/native branch fitting in this stage; not an RL result or full-course learned command policy.

Reference publication is exact lossless deduplication only: original 67 NPZ shards (13,915,280 bytes) reduced to 31 byte-unique originals (6,478,489 bytes), 36 aliases with unchanged original filename/SHA/rows mapped to canonical filename in `reference/index.json`. Actual training retained all original reference and label multiplicity; do not equate 22 episodes to independent layouts. Each shard <256KB; N+1 continuous integration chain and per-control observations verified including adjacent shard boundary equality. Full original aliases can be recreated byte-for-byte by copying canonical files. All failed attempt metadata/receipt hashes retained in training XZ.

## Independent heldout standalone comparison
Model frozen SHA256 `6e2cd25481c4b3715308a9ee01e63cb3b82bd8d7db2505734dc1e0f6cce6dd79` before validation and test and v33 supplementary integration. New seeds validation320940–321021 (2/domain) and test321100–321181 (2/domain) per source seed lists; 10 attempts each arm each split. Same normal start, original approach/traversal budgets, v21 baseline second/goal continuation for every arm. All attempted and common numerically valid denominators reported.

| Validation (10 attempts) | First-pass | Goal success | Contacts | Edge exits | Falls | Numeric-valid |
|---|---:|---:|---:|---:|---:|---:|
| Baseline |3|1|0|8|0|10|
| Feedback + baseline continuation |4|1|1|7|0|10|
| Reacquire + baseline continuation |4|1|1|7|0|10|
| Learned selector |5|1|0|5|1|9|

Validation learned seed320941 SECOND_TIMEOUT has excessive total normal force 651,692N (simulation numerical artifact, not hardware load); retained raw, excluded from *common*9-case comparison only. Common-valid first/goal baseline2/1, feedback and reacquire3/1, learned4/1; still same goal count and safety regression. One second-phase fall. Gate false.

| Independent test (10 attempts, all numeric-valid) | First-pass | Goal success | Contacts | Edge exits | Falls |
|---|---:|---:|---:|---:|---:|
| Baseline |4|1|0|6|0|
| Feedback + baseline continuation |4|1|1|5|0|
| Reacquire + baseline continuation |5|1|1|5|0|
| Learned selector |5|1|0|5|1|

Learned test actual first-pass domains nominal2, low friction1, strip high1, combined1, mass high0. One first timeout plus downstream second fall/timeout cases; no improvement vs reacquire first or full goal. Learned test607 alpha-inference controls in total; four of five first-pass episodes had active learned alpha. **Sole full-goal success seed321120 low friction had ZERO learned alpha controls**, as did sole validation goal seed320960. Thus not evidence that learned intervention caused successful entire goal. Stage gate requires strict first AND actual goal improvement vs each expert, no per-domain/terrain risk/numeric regressions including first-specific guards, all-attempt and common-valid both splits. Both fail; **no promotion**. Native learned local first passage gain over original baseline does not establish safer or better complete route. v33 independent continuation experiment uses same frozen actor and must remain separately labeled.

## Reproduction and live contract
```bash
python -m training_public.terrain_success_selector_v32 --mode train --output /tmp/v32
python -m training_public.terrain_success_selector_v32 --mode test --output /tmp/v32
python -m unittest discover -s tests -p test_terrain_success_selector_v32.py -v
```
Use `load_actor(ROOT/"models/terrain_success_selector_v32.npz")`, `first_prefix(e,actor)` returns status/trace/commands, compatible with v21 CourseProbe and no hidden placement. Raw training archive `evidence/success_selector_v32/training.json.xz`, frozen heldout validation/test XZ, exact label numeric NPZ + reference canonical shards and alias index (recreate original filenames for source fitting). No claims of hardware or real rescue/victim detection.
