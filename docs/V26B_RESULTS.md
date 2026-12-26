# v0.26b — supplementary historical v23 initialization, one matched round

This separate experiment leaves v26a unchanged. It was prespecified after the locked v26a training and validation: initialize all three fair schedulers from the same project-owned historical v23 Thompson actor instead of v20, to test whether a previously less risky (but stagnating) actor yields useful controllable correction data. No results from either prior heldout or this heldout are used for optimization. Fresh disjoint train 261700–261711, validation261940–261951, test261960–261975. Exactly one matched round of 12 actual normal-origin on-policy episodes, 40 cache queries and 800 AdamW updates per arm, same replay base, native 16-control paired future usefulness criterion, preguard, numerical/native risk audit and category/posterior scheduling as v26a. No synthetic poses or hardware run.

## Actual training
All three arms start with identical actual initial on-policy episodes: 12/12 physical onset, strict0/12,10 falls and2 timeouts, mean progress .450m,71 actual step pairs,27,470 native preparation+rollout substeps each. Actual eligible primary categories tracking82, stall336, support transition116, tilt59; edge/snag absent as primary, but multi-tags edge3 and snag5 present. None selected as multi-tag in candidate; explicit remaining coverage limitation. Candidate attempts: support-transition22, stall10, tracking6, tilt2; 8 reserved uniform random, 4 coverage quota, 28 controllability-posterior. Available primary groups all ≥2 attempts.

| Arm | Queries | Preguard abstain | Teacher safe | Accepted useful | Labels | Teacher native substeps | Learner native substeps |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform |40|2|37|4|64|6,010|5,980|
| Thompson |40|1|35|14|224|6,123|6,130|
| Controllability |40|2|36|10|160|6,080|6,080|

120 attempted queries; 115 admitted paired future queries, 230 actual native branches; 3,641 actual control transitions (teacher/learner), 36,403 native substeps. Candidate accepted support-transition8/stall2, no accepted tilt/edge/snag; fresh Thompson accepted support13/stall1. Same 800 actual updates, different real label counts. More selective controller does not beat fresh Thompson in useful label count on this initialization. Actual paired future raw numeric NPZ bytes retained in nine checksum-verified ZIP shards <900KB, exact full snapshot state/buffers and inference metrics in arm reports.

## Independent validation (12 attempted/ready per arm)
Strict0/12 all four arms. Risk count historical v23 6, Uniform9, Thompson0 (all12 timeout), Controllability2 (one fall, one clearance exit, ten timeouts). Zero risks in fresh Thompson did not mean task completion: original first-gap mean progress .087m, zero physical step pairs; candidate .259m,39 physical step pairs, historical .318m,16 pairs. Candidate flat mean .348m,20 pairs versus fresh Thompson .579m,31 pairs. No strict completion, validation gate failed. Results distinguish timeout from risk and never count timeout as success.

## Reproduce / assets
```bash
python -m training_public.terrain_controllability_init_v26b --mode train --output /tmp/v26b
python -m training_public.terrain_controllability_init_v26b --mode test --output /tmp/v26b
python -m training_public.terrain_controllability_pack_v26 --source /tmp/v26b --output /tmp/v26b_packed
python -m unittest discover -s tests -p test_terrain_controllability_init_v26b.py -v
```
Actual numeric weights `models/terrain_controllability_init_{uniform,thompson,controllable}_v26b.npz`, safe v23/v20 numeric loader. Reports and exact state snapshots `evidence/controllability_v26b/`, pair raw bytes and index in its pairs directory. Original v26a results untouched. Same-machine exact native repeat required, plus fixed physical/discrete archive tolerance on cross-CPU. No hardware or route deployment.

## Independent final test (16 attempted/ready each, 8 flat / 8 original)
| Arm | Strict /16 | Risk /16 | Timeout /16 | Mean progress m | Physical step pairs |
|---|---:|---:|---:|---:|---:|
| Historical v23 Thompson initial |0|10|6|.318|63|
| Uniform |0|9|7|.219|52|
| Fresh Thompson |0|0|16|.329|41|
| Controllability |0|2|14|.344|86|

Candidate reduces observed risks relative to historical initialization 10→2 and retains more actual movement (mean progress .318→.344m; pairs63→86), yet no strict completion. Original first-gap candidate .295m mean progress,50 pairs,2/8 falls vs historical .278m,12 pairs,4/8 falls. Flat candidate .392m,36 pairs,0/8 risks vs historical .358m,51 pairs,6/8 falls. Fresh Thompson avoids risks but stagnates: original .087m and zero pairs, all8 timeouts; flat .571m and41 pairs, all8 timeouts. Uniform original mean −.0003m and 8/8 falls, flat .439m /1 fall. The local controllability tradeoff is more favorable than initialization and uniform, but still zero strict successes and nonzero fall risk; both independent gates fail versus safer Thompson and strict completion remains unchanged. **No promotion.** This supplementary result does suggest initialization matters for the safety/progress trade-off, but separate seed cohort prevents a causal direct comparison with v26a's absolute rates. Native validation and final test each preserve all attempts, timeouts and risks; no further tuning.
