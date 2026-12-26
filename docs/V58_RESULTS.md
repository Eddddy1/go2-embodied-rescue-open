# v58: independent measured uncertainty transfer cohort

v57 trained from scratch, losing nominal/stress coverage despite a local
extreme-noise recall improvement. This stage asks whether a bounded
residual can preserve a stronger pretrained model instead. Same native
ray generator and measured 151-D fused / 15-D view disagreement inputs
as v55, fresh scenes only: 20 fit, 16 calibration, 24 independent test,
100 frames per scene. **6,000 static frames / 18,000 corridor labels /
9,204,000 native ray queries**, not locomotion physics steps. Extreme
noise/dropout/attitude/occlusion regime remains excluded from fit and
calibration. Labels describe simulator geometry, not physical load-bearing
or hardware safety.

The raw scene receipts and exact hashed feature shards are in
`evidence/support_residual_v58`; seed groups 58000–58009, 58100–58109,
58200–58207, 58300–58307, 60000–60007, 60100–60107, 60200–60207.
No overlap with v55 groups.
