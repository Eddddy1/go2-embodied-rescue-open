# Model card: v0.29 direct progress correction and v0.29b fixed reference blend

**Research-only, unqualified; no default promotion.** Two actual learned numeric direct gait actors are shipped, both warm-started from the project-owned v26b controllability checkpoint. v0.29b is a separate fixed action interpolation diagnostic, **not a third learned model or separately trained residual**.

| Artifact | SHA-256 |
|---|---|
| `models/terrain_progress_prior_curriculum_v29.npz` | `ba0a1e42e5ffcfbba22ef2de2c61cccc75aaa4d20e5cc82cc0b06f01198e46ab` |
| `models/terrain_progress_progress_aware_v29.npz` | `0b7ae6f69452b330e05d498e53c24557eaf65311c8dcb078a2df84c86cb21e78` |

## Contract, provenance, and intended experimental use

Existing v20/v23 direct actor: 256D measured native feature to 12 normalized absolute joint-target action values, clipped to [-1,1], mapped with the existing DEFAULT/SCALE target convention and native joint/torque-speed limits. Numeric NPZ loader `terrain_direct_distill_v20.load_actor` validates dimensions and finite values; no arbitrary deserialization. Direct heldout actor inference does not run the frozen reference policy. Both actors share physical state cache, starting model, teacher variants, guard, trust-anchor/base replay and optimizer schedule. The only comparison is the query scheduler.

v29b uses frozen rough reference inference and the already trained v29 progress-aware actor in every control: `a=(1-alpha)*a_reference+alpha*a_direct`. Fixed alpha=.15 chosen on separate development episodes; no additional learned parameters or optimizer updates. Reference policy remains required for this diagnostic. Do not describe the blend as a trained residual or independent direct actor.

## Actual training and disjoint evaluation

v29 training: 16 native normal-origin episodes, seeds290700–290715 (8 flat/8 original first-gap), all physically ready, zero strict completion, 3 falls/13 timeouts. Shared cache 916 actual observations/prior outputs and physically captured nonterminal integration states. Each actor: 48 attempted queries (10 uniform), 800 AdamW updates (LR .00012). Admitted snapshot queries compare four real native 32-control futures (learner, frozen reference, 50% reference blend, 25% reference blend). Pre-guard abstains, unsafe/nonprogressing futures retained rather than training labels. 87 admitted queries,348 branches,11,028 actual future controls/110,280 2ms physics substeps. Prior curriculum accepted 13 positive queries/408 labels, progress-aware6/192; shared anchor/base/correction loss .3/.1/.6, 916 anchor pairs. This is local measured utility and behavior cloning, not a safety certificate.

Progress-aware scheduler improves multi-tag coverage (tilt11 vs4; sole snag-tag query selected vs0, then pre-guard abstained), but no actual edge-tag cases existed, no accepted snag correction, and its 6 useful queries are fewer than baseline's 13. Native conditions and rejection counts are explicit. Do not assume generalized multilabel coverage, safe support through unmeasured states, or that local progress yields completion.

v29 validation seeds290940–290951, test290960–290975, completely disjoint from train; each arm ready on all attempts, flat/original equally represented. Strict first-gap success requires actual goal capture, upright/slow body, heading, measured step pairs and 15-control stable dwell. Timeout is failure, not success.

| Independent v29 test (16 attempts) | Strict success | Risks | Timeouts | Mean progress (m) | Physical step pairs |
|---|---:|---:|---:|---:|---:|
| Initial v26b |0|3|13|.295|94|
| Prior curriculum |0|5|11|.360|53|
| Progress-aware |0|8|8|.370|123|

Progress-aware original-domain risk 7/8 compared with initial3/8; both validation and test gates fail. Prior and candidate remain unqualified.

v29b separate seeds: coefficient selection 291700–291707 (alpha .15/.35 and comparators), independent validation291940–291951 and test291960–291975. On selection cohort .15 reaches strict3/8 (all flat), equals frozen reference, .35 reaches2/8; locked .15 before heldout. No test tuning or additional weights. Validation strict0/12 all arms; blend zero risks but 12 timeouts. Test strict0/16 all arms; blend1 clearance-exit risk/15 timeouts versus reference2 risks, initial v26b3, direct progress actor8. Blend original progress .555m /74 physical step pairs versus reference .553m /71; overall .564m vs reference .567m. Local safer movement is not full first-gap capture; both gates fail. Different seed cohorts cannot establish causal cross-experiment comparison with v29 direct rates.

## Evidence / limitations

- `V29_RESULTS.md` and `V29B_RESULTS.md` record full protocol, actual split metrics, reproduction commands, negative results and limitations.
- `evidence/progress_correction_v29/`: actual anchor samples, selected exact states/controller buffers, all four sampled native futures in byte-preserving numeric NPZ ZIP shards with SHA-256 manifest, all attempted outcomes and model update curves.
- `evidence/reference_blend_v29b/`: independent coefficient-selection and heldout real native outcome receipts and fixed-alpha record, no additional checkpoint.
- Five stage tests passed, covering cache/anchor hashes, coverage quota, native branch and blend same-runner exact repeat, fixed archive physical tolerances when cross-CPU trace bytes differ, and numeric model contracts.
- Simulation only. No physical deployment, no hardware load assessment, no default route modification, no victim-detection or rescue-completion claim. Numerical/force/edge/fall guards only establish the implemented native checks; they do not prove safety, and both training approaches remain unable to complete strict heldout first-gap tasks.
