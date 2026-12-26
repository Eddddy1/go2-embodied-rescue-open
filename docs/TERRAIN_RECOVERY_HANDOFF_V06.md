# v0.6 recovery-to-locomotion handoff

**Native simulator only.** Recovery is not equivalent to resumed navigation. Two additional predeclared cohorts measure the actual recovered physical state followed by straight relative-heading gait, without resetting pose, velocity or contact. The recovery actor (external reference or independently initialized student) runs the existing 4.4 s stable-stance test; if successful, keep physical state, initialize new actor history to zero, ramp command to .4 m/s over .5 s, blend standing-to-locomotion position target over .30 s. Track relative heading and cross-track using simulator state. To succeed in the subsequent fixed 3.0 s interval the robot must advance ≥.50 m along its recovered heading, never fall (upright <.55 or base height <.19 m) and never exceed .35 m lateral displacement. No goal-navigation planner, no absolute orientation alignment or real robot.

## Study A: isolated recovery plus frozen gait (seeds 60910–60917)

| Recovery actor | Recovered | Resumed gait success | Flat | Raised strip |
|---|---:|---:|---:|---:|
| External frozen plain PPO | 16/16 | 4/16 | 4/8 | 0/8 |
| Native random-init student | 16/16 | 4/16 | 4/8 | 0/8 |

No falls/out-of-track events in the 3-second gait window; the other 12 each miss the distance requirement. Both recover successfully under the previous metric but the 45D frozen locomotion actor cannot reliably resume motion, especially on raised strips. The student replicates the teacher's paired outcome pattern, not newly proven general navigation. [Raw receipts](../evidence/terrain_recovery_handoff_v06.json).

## Study B: same student recovery + alternative 235D measured gait (fresh 60920–60927)

The same student recovers every pose, and every original physical recovery receipt is **exactly equal** across the two gait arms. The 235D reference obtains actual simulated height scan, adapted joint-order and torque/speed envelope (pinned v0.4 contract); the frozen baseline uses the 45D original contract. Common heading target, blend, target speed, distance/time criteria.

| Gait backend | Recovered | Resumed gait success | Flat | Raised strip |
|---|---:|---:|---:|---:|
| Original 45D frozen | 16/16 | 4/16 | 4/8 | 0/8 |
| Measured 235D reference | 16/16 | **9/16** | 4/8 | **5/8** |

Neither arm falls or exits the .35 m cross-track window; remaining cases terminate due to insufficient progress within 3 s. Independent, small synthetic cohort still not enough for a default promotion; this is a forward gait handoff only. Ground geometry is not altered; geoms are merely assigned to existing ray-scan group 5 after recovery. [Raw paired receipts](../evidence/terrain_recovery_handoff_scan_v06.json).

## Reproduce

```bash
python -m training_public.terrain_getup_frnet_fetch_v06 --output /tmp/frnet_model_2000.pt
python -m training_public.terrain_recovery_handoff_v06 --teacher-checkpoint /tmp/frnet_model_2000.pt --temporary-npz /tmp/frnet_actor.npz --student-checkpoint models/terrain_getup_student_v06.npz --output training_runs/handoff.json
python -m training_public.terrain_recovery_handoff_scan_v06 --student-checkpoint models/terrain_getup_student_v06.npz --output training_runs/handoff_scan.json
```

No external tensors redistributed. See the [student model card](terrain_getup_student_v06_model_card.md) and [reference recovery model card](terrain_getup_v06_model_card.md). The next task is to safely resume locomotion after recovery across both side orientations and terrain layouts, then verify a waypoint route; not a true rescue system validation yet.
