# v0.18 — independent physical-domain stress and exploratory integration

## Protocol: no borrowed training/test results

The v16 phase classifier and v17 snag-release classifier are both unqualified. Here they are tested as separate *diagnostic* arms and a combined event-gated live arm, never promoted. Every attempted route starts at normal native reset and recreates the same seed-specific model; first original gap is the exact v14 analytic prefix, followed by original v14 envelope controller. No captured onset restoration, pose assignment after normal reset, artificial wrench, or geometry relaxation during a live task. After a genuine first-gap stable handoff, the integrated arm can activate the one-shot v17 measured original-strip leg-contact detector (priority), or v16 after ≥15 slow controls, requested velocity >.18m/s, support and body guard. Active phase uses its learned/calibrated command interface (.12m/s for v16, retract/reach commands for v17), then resumes v14. No domain ID or true randomization parameters are given to the actors. Existing pretrained/reference low-layer gait weights remain pinned and frozen.

Five fixed **physical** domain recipes (random factors seeded independently per normal original scene, applied before time zero only):
- Nominal original geometry, mass and friction;
- Low sliding friction multiplier .62–.78 on native ground and robot collision geoms;
- Robot-body mass and inertia scaled 1.10–1.20 consistently (no actuator range changes);
- Original third-strip half-height and center height ×1.10–1.22, actual downward ray checked;
- Combined three shifts with identical bounds, independently sampled.

All original scene fixed/irregular parity preserved, tall obstacles unchanged. Validation: 20 distinct seeds, four/domain. Independent test: 30 distinct seeds, six/domain. New seeds 18000–18083/18200–18285 are disjoint from all prior stage training and evaluation. Each seed has five matched arms, full attempt denominator retained, prefix and exact domain setup/initial-state hashes checked equal. No tuning on validation/test; all five arms and seeds predetermined. Strict native 2ms body AABB ±.8m and >1N obstacle contact stop, original falls/stable completion; additional total normal force >10,000N, any new warning, or nonfinite state makes numeric sanity invalid. All raw geometric outcomes are retained; all-attempt success requires numerical validity, and both pairwise-common and all-five-common eligible summaries are published. Numeric sanity marks are diagnostic, not hardware load limits or a safety claim. A 50Hz-audit pilot on validation baseline was replaced before test by full 2ms monitoring; exact physical trace/final/substep match was confirmed, only 2ms audit results are used here.

## Actual results

250 full native normal-start attempts, **1,442,204** physics substeps. Validation shared first passage 11/20, test 15/30. Both completion and safety regression gates are evaluated overall and separately for terrain family and physical domain. Raw success here equals numerical-valid success since no success came from invalid attempts.

| Cohort/mode | Both-box success | Body exits | Contacts | Falls | Numeric valid |
|---|---:|---:|---:|---:|---:|
| Val baseline | 4/20 | 8 | 1 | 0 | 19 |
| Val v15 heuristic | 3/20 | 11 | 1 | 0 | 20 |
| Val v16 step only | 4/20 | 8 | 1 | 0 | 19 |
| Val v17 snag only | 3/20 | 7 | 2 | 0 | 19 |
| Val integrated | 3/20 | 7 | 2 | 0 | 19 |
| Test baseline | 4/30 | 12 | 3 | 0 | 28 |
| Test v15 heuristic | 4/30 | 15 | 4 | 0 | 28 |
| Test v16 step only | 3/30 | 13 | 3 | 0 | 28 |
| Test v17 snag only | 4/30 | 13 | 5 | 0 | 28 |
| Test integrated | 4/30 | 14 | 4 | 0 | 28 |

All-five common valid validation19/test28, baseline→integrated 4/19→3/19 and 4/28→4/28. Test conditional on actual first-gap handoff baseline and integrated both4/15. Integrated applied 1,068 nonzero step and 234 snag residual controls in test, stalls in the raised-strip window 3,365→1,676 measured controls, but successful completion remains unchanged and risk increases; shorter runs may also reduce stall sample count. Independent test success seeds are identical, no new integrated success; validation regresses nominal seed18002 to contact.

| Test domain | Baseline | Integrated |
|---|---:|---:|
| Nominal | 1/6 | 1/6 |
| Low friction | 0/6 | 0/6 |
| Increased mass | 0/6 | 0/6 |
| Increased third-strip height | 2/6 | 2/6 |
| Combined | 1/6 | 1/6 |

The independent physical-domain study does **not** establish sim-to-real or full rescue. Severe warning-insensitive contact anomalies were recorded: validation combined seed18081 baseline peak752,361.66N; test nominal seeds18201/18205 baseline peak652,703.40/648,834.33N. All five arms' common masks preserve these attempts as invalid rather than hiding them, and raw outcomes remain available. These are native simulator numerical artifacts, not plausible hardware force ratings.

## Reproduction

```bash
for split in validation test; do
  for arm in baseline v15_heuristic step_only snag_only integrated; do
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m training_public.terrain_domain_gate_v18 --output training_runs/domain_v18 --split "$split" --arm "$arm" --workers 4
  done
done
python -c "from pathlib import Path; from training_public.terrain_domain_gate_v18 import summarize,pack; p=Path('training_runs/domain_v18'); summarize(p); pack(p,Path('training_runs/domain_packed_v18'))"
python -m unittest discover -s tests -p test_terrain_domain_gate_v18.py
```

[Lossless exact archive index](../evidence/domain_gate_v18/index.json), [complete all-attempt/common-eligibility summary](../evidence/domain_gate_v18/summary.json). [Native selected test retained-success video](../assets/terrain_domain_v18_demo.mp4) seed18202: both integrated and baseline succeed; skill active only in integrated arm and **not** a new success.

## Three-stage conclusion

v16 support-weight transfer helps unloading but fails full forward reach/recontact. v17 local snag classifier gives limited local conditional improvement but adds a fall. v18 under novel physical conditions fails overall and per-domain promotion gates; keep frozen v14 experiment comparator and stable main unchanged. Next development should learn a true phase-aware dynamic stance-to-swing transition on separately balanced native support regimes; then require reliable foot placement/recontact and risk non-regression before full-route integration. Evaluate solver/contact artifacts independently instead of treating numerical force as real load.
