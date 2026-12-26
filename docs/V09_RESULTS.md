# v0.9 — peak-constrained recovery and physical obstacle routes

**Research results, not a promoted controller.** The earlier cloud executor temporarily failed to attach, so the actual MuJoCo experiments ran on a dedicated GitHub-hosted runner. Both experimental jobs, the training checks and navigation smoke suite completed successfully. Success of CI means the experiments executed; it does not mean their policies passed evaluation.

- [Experimental commit](https://github.com/Eddddy1/go2-embodied-rescue-open/commit/f5e8be7a3d6f61500dfe28bd881238ced3b0f234)
- [Native experiment run 51889667206](https://github.com/Eddddy1/go2-embodied-rescue-open/actions/runs/51889667206)
- [Predeclared protocol](V09_EXPERIMENT_PROTOCOL.md); [peak complete report JSON.gz](../evidence/terrain_peak_recovery_v09.json.gz); [route complete report JSON.gz](../evidence/terrain_obstacle_route_v09.json.gz).

## Peak-constrained dynamic recovery

44 newly generated physical walking/fall attempts, 42 eligible (train 12/12; validation 11/12; test 19/20). Train-only CEM: 16 parameter vectors, 192 candidate rollouts, **25,381 actual 20 ms control updates**, with train-only termination when the peak cap is breached. Separate evaluation runs use the full 220-step horizon unless the common emergency cutoff is reached. The peak metric is sampled base XY displacement from the post-settle origin, not the swept body envelope or a continuous-time guarantee. Strict success requires peak <=0.65 m and final stable stance with final displacement <0.65 m. The candidate selected the exact no-change vector [0,1,0,0,0,35]. It is a six-parameter search result, not a new neural policy.

| Arm | Validation peak / 11 | Test peak / 19 | Test terminal / 19 | Test peak breaches | Test mean peak (m) |
|---|---:|---:|---:|---:|---:|
| Same-PD direct | 1 | 2 | 3 | 5 | 0.535 |
| v06 | 5 | 9 | 9 | 10 | 0.698 |
| v08 recenter + stance | 5 | 9 | 15 | 10 | 0.698 |
| CEM candidate | 5 | 9 | 9 | 10 | 0.698 |

Negative direction: candidate 0/10, all ten peak breaches, mean peak 0.937 m; positive direction 9/9. v08 terminal recovery improves to 6/10 in the negative direction but all earlier peaks still breach. Both peak gates fail, **retain v06 baseline**. Selection was frozen before new validation/test state generation. The train search's early-exit mean peak is not directly comparable to full-horizon holdouts. Direct standing's smaller mean peak is not equivalent to recovery (only 2/19 peak-constrained successes).

## Obstacle-aware continuous route

42 actual native trials = 14 paired fresh seeds x 3 controllers, two generated physical tall box colliders, fixed and irregular ground. Original local reanchor, obstacle-inflated known-map A*, and horizontal measured ray-hit occupancy are distinct arms. Known map has exact box positions; range-map sees only the dedicated tall obstacle geometry group and uses ideal MuJoCo odometry. All arms use the same prior 235D terrain gait, v06 stance recovery, push criterion and continuous physics. Physical tall-box contact >1 N is checked at each 2 ms substep and stops the episode. A contact count here is a per-episode event count, not a force integral.

| Split / arm | Complete | Detected falls | Recovered | Obstacle contact | Corridor exit |
|---|---:|---:|---:|---:|---:|
| Development local | 0/4 | 4 | 4 | 4 | 0 |
| Development known | 0/4 | 4 | 3 | 4 | 0 |
| Development range | 0/4 | 4 | 3 | 2 | 1 |
| Validation local | 0/4 | 4 | 3 | 4 | 0 |
| Validation known | 0/4 | 4 | 4 | 1 | 3 |
| Validation range | 0/4 | 4 | 4 | 1 | 2 |
| Test local | 0/6 | 6 | 4 | 5 | 0 |
| Test known | 0/6 | 6 | 4 | 3 | 3 |
| Test range | 0/6 | 6 | 5 | 3 | 3 |

Obstacle-aware replanning trades contacts for corridor exits. Some contacts also occur during the recovery phase, where the navigation map does not constrain recovery motion. No controller completes the obstacle route; no route promotion. The next experiment should constrain predicted traversable width and body tracking after recovery, reduce command speed through lateral bypasses, and optimize recovery from the actual early fall state rather than merely blending a frozen actor.

## Evidence and reproducibility

- Both original CI ZIP archives downloaded and verified against their server SHA256 digests: peak `9e9843facf41a1a28279a257bc664bf4a9941e4ce30a18513b4f7c91b843dfdf`, route `f9aa5f31d7a80f75a18b0e6aea1ef90ae92ac9a71451b99615994d5605a734e3`.
- Three [compact state shards](../evidence/dynamic_fall_v09_data) retain exact trigger and post-settle vectors for every attempt. All original full walking and settle histories were checked against manifest hashes before compaction; regenerate full archives with the frozen generator and seed/config from each manifest. Original uncompressed JSON reports are preserved losslessly as gzip. The [numeric candidate parameter file](../models/terrain_peak_recovery_v09_candidate.npz) is the exact artifact. No private data, external checkpoint tensors or real-world claims.
- Reproduce from checkout using commands in the [protocol](V09_EXPERIMENT_PROTOCOL.md). CI artifacts had 14-day retention; the committed reports, compact vectors and generator provide persistent evidence.
