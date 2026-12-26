# v0.19 — verified easy-terrain physical stance-to-swing step

The v16 stance-residual approach did not complete unloading, advance and recontact. v19 deliberately returns to easier native support states, develops an absolute stance-target/virtual-body IK controller and bounded support preload, and physically executes the lift/reach/lower sequence. Preload is encoded as actuator joint targets, not external wrench or pose assignment. Two train-only failed prototypes remain in the evidence. No test tuning.

**Native training:** 16 distinct flat train attempts, all genuinely settled measured support; four actual profiles each, 64/64 strict physical step success; 102,960 actual 2ms substeps, 450 supervised optimizer updates. All 16 labels select the same longer profile1, so the classifier is effectively a constant profile choice, not demonstrated adaptive learning.

| Locked independent task | Frozen onset joint hold | Fixed profile0 | Selected profile1 |
|---|---:|---:|---:|
| Flat validation | 0/8 | 8/8 | 8/8 |
| Flat test | 0/12 | 12/12 | 12/12 |
| Unseen 2.6/4.0cm pad test | 0/12 | 12/12 | 12/12 |
| Final loaded contact on actual pad | 0/12 | 12/12 | 12/12 |

Real native unload, forward foot placement and stable four-foot recontact achieved; no nonfoot contact, falls or numerical risk stops. Mean lift .0844m, flat forward .1227m, pad forward .1233m. Absolute low-layer skill works in this **isolated simple terrain**, not original high rubble, a walking gait, complete route or hardware. Learned-selected profile ties fixed heuristic; no strict superiority/promotion.

[Detailed experiment, numeric label/data and API](terrain_cartesian_step_v19.md) · [exact heldout 4cm-pad native step video](../evidence/terrain_cartesian_step_demo_v19.mp4): seed191061 FR, lift .085m, forward .127m, actual loaded pad dwell10. Prior defaults/main unchanged.
