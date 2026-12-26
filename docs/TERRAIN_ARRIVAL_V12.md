# v0.12 short waypoint arrival: predictive teacher and imitation student

Native simulation only. The v11 235D gait and its 55D learned 0.2s response predictor are frozen. A new finite command lattice uses predicted displacement, final velocity and estimated stopping position; train a new 59D goal-conditioned MLP imitation student (64/48 SiLU, bounded tanh command output) on native teacher-visited state/command pairs. Reference commands, state and actual target displacement are measured at execution, not future state inputs. 4 distance bins (.24/.37/.52/.66m ±.025m), both fixed and irregular terrain, two warmup speeds. Strict success: endpoint error <.065m and lateral <.065m, yaw error <.18rad, speed <.12m/s, upright>.92 for 15 consecutive control updates. No obstacle in this primitive task. Physics continuous after warmup. Three teacher parameter variants evaluated only on 16 dev seeds, selected variant index 1; subgroup gate failed. 48 independent train-only teacher trajectories, 41 successes, 533 actual visited-state labels (including failed trajectories), 1,500 AdamW supervised updates. Teacher selection and student weights frozen before val/test.

| Independent evaluation | Analytic | Predictive teacher | Imitation student |
|---|---:|---:|---:|
| Validation 16 | 13 | 13 | 15 |
| Test 24 | 14 | 22 | 19 |
| Test falls | 0 | 0 | 1 |
| Test side exits | 0 | 1 | 1 |
| Mean test final error m | .08094 | .04945 | .06785 |

No all-distance promotion: dev and independent subgroup/risk gates fail. Teacher has a new side exit; student new fall and side exit. Safety differs from endpoint error. Training label count is not task success.

## Restricted medium-short arrival hypothesis
After first evaluation freeze both candidates and explicitly restrict the distance to .345–.395m (target .37±.025m). Use completely fresh 12 validation and 20 test seeds, no retuning, preserve wider-domain failed result. The teacher passes both independent strict gates:
| Restricted new cohort | Analytic | Predictive teacher | Student |
|---|---:|---:|---:|
| Validation success | 11/12 | 12/12 | 11/12 |
| Test success | 11/20 | **18/20** | 17/20 |
| Test falls | 0 | 0 | 1 |
| Test exits | 0 | 0 | 1 |
| Test mean final error | .06741m | **.02869m** | .07068m |

The teacher improves mean final error 57.4% with no new falls/exits on restricted fresh cohort; student fails. Teacher uses v11 learned dynamics plus model-predictive objective; it is not the imitation student. Qualified **only** in restricted isolated arrival conditions; no general route or hardware promotion.

Reproduce:
```bash
python -m training_public.terrain_arrival_v12 --output training_runs/arrival_v12
python -m training_public.terrain_arrival_v12 --medium-only-from training_runs/arrival_v12 --output training_runs/arrival_medium_v12
```
[Full raw general evaluation index](../evidence/terrain_arrival_v12/index.json) (four gzip phase shards and ordered metadata reconstruct original exact JSON), [restricted report](../evidence/terrain_arrival_medium_v12.json.gz), [native data](../datasets/arrival_v12), [numeric student](../models/terrain_arrival_student_v12.npz).
