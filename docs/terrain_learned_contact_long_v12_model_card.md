# v0.12 separate long-horizon native contact-brake teacher

**Diagnostic learned gain selector, not a promoted replacement.** Companion experiment to v12 80ms teacher, predeclared while original validation/test were still executing. Same measured state features, same seven bounded actuator-only action choices and same source-controller/physical gate; expanded branch predictive horizon up to 12 native policy controls (240ms), clipped at remaining brake duration. Live behavior still replans and executes only four controls (80ms) from actual current state. Each branch restores complete integration state and previous action/origin for offline cost labels only; live behavior never resets. No external force during braking, no real robot/hardware validation. Goal is anticipation of later peak and velocity rather than short-sighted immediate torque. Independently randomly initialized 57→64→32→7 MLP, not copied from external actor weights.

Same 19 archived v11 actual brake-entry states and two train-only full-fall groups (v11 train and v12 train), plus same separate train-only DAgger fall group. Original fitted model and past heldout outcomes not used for new fitting. New validation seeds121040–121047, 15/16 eligible; independent test121060–121071, 23/24 eligible. Train/DAgger arrays regenerated with new teacher choices from actual native responses.

## Actual data and optimization

234 original BC labels, counts [38,6,15,12,99,27,37], 15,232 actual branch controls and 8,778 live controls. Full teacher train strict18/38, negative0/20, mean negative peak .9405m (original short-horizon teacher .9540m on same training states). DAgger45 additional native teacher labels, counts [5,2,0,2,20,7,9], 2,898 branch controls and 3,300 on-policy live controls. Total279 labels; 18,130 branch controls +12,078 live =30,208 controls /302,080 actual physics substeps. BC 100 epochs/300 updates CE1.961→.590; DAgger60 epochs/240 updates CE .485 final. Combined short and long experiments: 557 real labels, 25,382 branch+24,156 live=49,538 controls /495,380 native physics substeps, 1,080 optimizer updates. Evaluation excluded; not an RL training interaction claim. All original observation/action/cost arrays are released in numeric NPZ with hashes; independent seed groups and full trajectory receipts in lossless compressed JSON.

Validation both BC and DAgger strict7/15 same v06/v08/v11, negative0/8, positive7/7. DAgger diagnostic selected by tie lower mean peak .65235m vs BC .65360m; negative mean .867m vs v06 .915/v11 .879, terminal8 vs v06/v11 7 and v08 11. Strict gate fails, no promotion.

| Fresh test 23/24 eligible | Strict peak+terminal | Terminal only | −Y | +Y | Flat / strip |
|---|---:|---:|---:|---:|---:|
| Direct stand | 1 | 3 | 0/12 | 1/11 | 0/1 |
| v06 | 11 | 11 | 0/12 | 11/11 | 5/6 |
| v08 | 11 | 18 | 0/12 | 11/11 | 5/6 |
| v11 torque | 11 | 11 | 0/12 | 11/11 | 5/6 |
| Long DAgger diagnostic | 11 | 11 | 0/12 | 11/11 | 5/6 |

Both gates fail. Negative mean peak .877m vs v06 .912/v11 .865; first-upright horizontal speed 1.232m/s vs v06 1.446/v11 1.369 (~10% lower than v11), post-up relative excursion .185m vs .180/.176m. All 12 negative cases actual brake before cap; 1,705 nonzero native torque substeps; learned decisions {4:30,6:19,0:14,5:4,2:2,3:1}. Genuine adaptive learned control reduces measured speed, but does not solve travel beyond .65m, and mean peak slightly worse than frozen v11. All negative cap breaches remain. No promotion.

## Reproduction

After primary training data exists as described in its card, run module training_public.terrain_learned_contact_long_v12 modes fit_data, train, generate_test, test in sequence with --original-data training_runs/brake_v12_data --data training_runs/brake_long_v12_data --output training_runs/brake_long_v12_run, native pinned assets. New compact validation/test under evidence/dynamic_fall_v12_data/v12_long_validation and v12_long_test; numeric 57D labels/action/costs evidence/terrain_learned_contact_long_labels_v12.npz; model files long selected and separate BC and DAgger. Config and lossless compressed full training/report receipts in configs/ and evidence/. Test test_terrain_learned_contact_long_v12 checks label SHA256, exact shapes and strict numerical loading. Frozen selected candidate replay from actual compact states exactly matches all recorded test receipts. Engineering evidence only; prior teacher attribution as v06, project code Apache-2.0. No hardware deployment or real collision envelope validation.
