# Release and limitations

- [x] Project code authorization confirmed by repository owner; Apache-2.0 for project code.
- [x] Source-only whitelist, no private archive, device logs, raw datasets, competition assets or private model.
- [x] Pinned Go2 BSD-3-Clause model and third-party BSD-3-Clause policy card; separate attribution and checksums.
- [x] Original procedural worlds, 24 native MuJoCo rollouts, raw results and failure analysis.
- [x] Bilingual README and offline verification (27 tests).
- [ ] GitHub-hosted CI and new repository visibility verified at publication.
- [ ] Original trained model/data redistribution not established; reproducible new baseline is not historical experiment reproduction.
- [ ] Sensor-based perception/localization, real robot and debris locomotion robustness remain research work.

Use an independent Git history from a clean source snapshot. Never change the original archival repository's visibility. Generated cache and raw private material must not be committed.

## v0.1
- [x] New project-trained numeric checkpoints, model cards, reproducible generators, held-out data and failure receipts.
- [x] Native map-free hybrid closed-loop evaluation and replay; raw GRU remains unsuccessful.
- [x] Corrected-frame terrain paired trials; robust residual gains not established.
- [ ] Safe support recall, fully learned navigation, dynamic localization and real robot validation remain unresolved.

## v0.2
- [x] Direct-command high-level GRU closes the loop on 17/18 fresh trials; additional noisy-sensor trials 6/6.
- [x] Near-ground sensor measurements, scene-level split, calibration and stress-test receipts.
- [x] Native terrain-ray feedback and documented negative recovery experiment.
- [ ] Reliable mixed-course terrain locomotion, nominal and stress support safety compliance across all scenes, real-world localization and physical verification.

## v0.3
- [x] Wider scene families, equal protocol paired evaluation, new data shards and memory fix.
- [x] Dual-view native depth rig; aggregate stress unsafe point estimate ≤2.5% on independent test.
- [x] Risk-constrained terrain selection and documented rejection of regressing candidates.
- [ ] Per-scene support risk, interval target, and real-world sensor robustness; irregular rubble traversal and physical fall recovery unresolved.

## v0.4
- [x] Native 50 Hz failure instrumentation and exact baseline replay.
- [x] Pinned 235D external terrain-scan reference and paired scan ablation.
- [x] Actual learned joint/foot/direct PPO and student trials, numeric checkpoints, validation and negative outcomes.
- [ ] No fall/corridor per-family regression gate passed for candidate promotion; true stand-up and physical terrain validation unresolved.
