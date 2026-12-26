# v0.13 second original gap: initialization audit and native action learning

The v12 isolated gap initialization set standing root z=.34m on the raised strip, without checking feet/terrain penetration. At sampled fixed/irregular layouts MuJoCo measured ~.05–.06m penetration at the second entrance (first entrance also had penetration). This is a confound in earlier isolated initialization, not a claim that prior continuous route experiments were invalid. Those used normal reset, no teleport.

## Corrected initialization comparison

Same exact original two tall boxes and fixed/irregular terrain; isolated second-gap entry x = 2.01m, Y midpoint of selected gap. Corrected condition adjusts height at **time zero only**, using measured robot-ground contact distances until no penetration >1mm remains. The adjusted pose is not a proven stable stance (some feet sit above lower strips and settle physically); no state assignment, force or teleport during the trial. Legacy and corrected differ in initial height, not same exact initial integration state. Corrected and learned student share the same actual corrected initial pose in each pair. Physical obstacle contacts >1 N and body collision AABB lateral bound ±.8 m checked every 2ms.

## Native branch teacher and supervised learning

16 train trials (8 seeds ×2 sides) on corrected initial poses. At each live 8-control (.16s) decision evaluate six high-level bounded commands in native matched state branches (progress, clearance/fall/contact, lateral offset and upright cost). Restore complete integration vector, control buffers and physics time after each offline branch, then execute winning action once on live physical state. Train a randomly initialized 59D state-to-class MLP on the 480 actual action labels and actual 6-way outcomes, 1,000 gradient updates. Frozen 235D locomotion actor unchanged. 229,467 offline branch physics substeps +39,075 live native physics substeps =268,542 2ms physics substeps (not policy steps or PPO). Teacher train success2/16. Labels heavily favor high-forward class (380/480); low training CE does not imply a reliable skill.

| Fresh second-gap test 16 per arm | Legacy .34m height | Corrected height | Corrected + student |
|---|---:|---:|---:|
| Complete | 0 | 0 | 0 |
| Physical contact stops | 0 | 1 | 2 |
| Body corridor exits | 4 | 1 | 1 |
| Falls | 1 | 1 | 0 |
| Mean final x m | 2.1524 | 2.1548 | 2.1858 |

Mean legacy initial contact distance −.06180m on test; corrected mean lift .12172m and final minimum robot-world contact distance 0m before time advances. The test still fails; simply avoiding overlap does not establish stable traversability. Independent validation 0/12 across all arms. Student reduces some exits/falls but adds contact; no isolated gate and no promotion. Next task needs valid terrain-aware stance/entry and progress skills over the transverse raised strip, not extrapolated claims based on initialized pose.

[Lossless report index](../evidence/terrain_second_gap_v13/index.json), [native training labels](../datasets/second_gap_v13/train.npz), [numeric model](../models/terrain_second_gap_student_v13.npz).
Reproduce: `python -m training_public.terrain_second_gap_v13 --output training_runs/second_gap_v13` (pinned assets, training dependencies). Only native simulated evidence.
