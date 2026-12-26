# v0.6 native random-initialized recovery student (teacher-supervised)

## Origin and usage

This is an independently randomly initialized, project-trained 45D student imitating a frozen plain-PPO companion Go2 recovery teacher from the published FR-Net repository. It is **not an independently learned PPO**, a mass-contact prediction implementation, or a copy of external teacher tensor bytes. Training uses only native MuJoCo observations and teacher-generated clipped action targets, with the same source-aligned transfer sensor/action contract and PD30/.8. Source provenance, SHA-verified local-only restricted actor extraction, coordinate assumptions, virtual platform, reset and success criterion are detailed in `docs/terrain_getup_v06_model_card.md`.

Upstream attribution: lu-yidan/FR-Net, pinned commit 85c872d9bef0a74716d8d3fb1e89606c8a42101e, [Go2 recovery documentation](https://github.com/lu-yidan/FR-Net/blob/85c872d9bef0a74716d8d3fb1e89606c8a42101e/docs/go2_recovery.md), [root BSD-3-Clause license](https://github.com/lu-yidan/FR-Net/blob/85c872d9bef0a74716d8d3fb1e89606c8a42101e/LICENSE), full copyright/conditions/disclaimer in `licenses/FR-Net-upstream-BSD-3-Clause.txt`. Upstream binary checkpoint is committed to this BSD-licensed repository; no separate checkpoint-specific licensing terms were found or legal certification obtained. The student is a teacher-dependent research derivative, not a claim of exclusively original knowledge or upstream endorsement. Project training code is Apache-2.0; the upstream BSD notice is retained for this derivative research artifact. No teacher checkpoint, extracted external tensors, or teacher dataset bytes are redistributed. Obtain teacher from the upstream Git blob via verified on-demand download. Any downstream use outside the documented research scope should review upstream model terms.

## Training and model selection

Architecture: normalized 45-input MLP 256/128/64 ELU, 12 raw action outputs, random initialization seed 60701. 64 teacher trajectories from fresh side-left/side-right train seeds 60700–60731 (32 flat and 32 strip), all successful, **14,080** state/action labels (220 per episode). 60 epochs BC using MSE, AdamW, 3,300 updates; mean loss 3.50090→0.001050. DAgger separately collected 32 student-driven rollouts at seeds 60800–60815, all completed successfully, 7,040 additional teacher labels, then 30 epochs on combined 21,120 labels, 2,460 additional updates, final loss .000797. DAgger is an experimental candidate; no copied teacher parameters.

Validation seeds 60750–60757, distinct from both train/DAgger groups, 16 full-side episodes: BC 16/16 and DAgger 16/16. Predefined tie selects simpler BC. Thus **released selected model** `terrain_getup_student_v06.npz` is BC-only (14,080 labels/3,300 updates); `terrain_getup_student_dagger_v06.npz` is the unselected DAgger experimental model. The test was never used to select models. Fresh test seeds 60760–60771 do not overlap any earlier v0.6 transfer or training/validation group.

| Independent fresh test | Success | Left | Right | Flat | Strip |
|---|---:|---:|---:|---:|---:|
| Source-PD direct stand | 0/24 | 0/12 | 0/12 | 0/12 | 0/12 |
| Frozen teacher | 24/24 | 12/12 | 12/12 | 12/12 | 12/12 |
| Random-init BC student | 24/24 | 12/12 | 12/12 | 12/12 | 12/12 |

Selected checkpoint independently strict-loaded and replayed; all 24 per-trial receipts exactly matched. Independent label regeneration recreated each group's exact rollouts and counts; per-episode receipts match, and SHA256 of generated float32 observation and action arrays are recorded. **Original fit arrays were not hashed**, so no original-array byte-identical claim is made. These are supervised native simulator trajectories, not real robot or private competition data.

## Reproduce

```bash
python -m training_public.terrain_getup_frnet_fetch_v06 --output /tmp/frnet_model_2000.pt
python -m training_public.terrain_getup_student_v06 --checkpoint /tmp/frnet_model_2000.pt --temporary-npz /tmp/student_teacher.npz --output training_runs/getup_student_v06
python -m training_public.terrain_getup_student_data_v06 --checkpoint /tmp/frnet_model_2000.pt --temporary-npz /tmp/regen_teacher.npz --bc models/terrain_getup_student_v06.npz --output training_runs/getup_student_data_v06 --save-arrays
python -m unittest discover -s tests -p test_terrain_getup_student_v06.py
```

Inference `training_public.terrain_getup_student_v06.load` strictly validates numeric NPZ data, uses normalization buffers, and returns a 45D actor for the source-aligned transfer adapter (not the native v0.5 48D locomotion PPO). Evidence contains full seeds, counts, training curves, all episode receipts, separate regenerated data hashes, and exact test replay. No claim of arbitrary fallen poses, upside-down recovery, dynamic locomotion handoff, same-source simulator results, real robot transfer, or deployment safety.


Selected native paired replay: [student versus source-PD direct stand, raised strip seed 60761](../assets/terrain_getup_student_v06_demo.mp4), [exact terminal receipt](../evidence/terrain_getup_student_v06_replay_video.json) matches the reported held-out test. This is a selected visual illustration, not an extra test. Straight-gait handoff is addressed separately in [TERRAIN_RECOVERY_HANDOFF_V06.md](TERRAIN_RECOVERY_HANDOFF_V06.md).
