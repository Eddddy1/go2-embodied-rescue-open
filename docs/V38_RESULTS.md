# v38 — actual mixed-risk second-stage counterfactual ranking

**Outcome: trained, but not qualified.** v34's isolated mixed-group result did not generalize; this experiment generates genuinely independent matched native action branches from normal-origin *carried second-stage* course trajectories. No physical state assignment during source course, no future baseline action oracle. Branches restore exact numeric mjSTATE_INTEGRATION plus reference_last/last/cmd; archive preceding 12 issued targets, 12 measured feature transitions and commands. Every candidate uses same initial state and the original native 2ms physical guards. Candidate plans are fixed before evaluating outcomes: hold, bounded extrapolation, translated past-cycle plan, and six symmetric ±0.12rad paired joint offsets. 12-control (0.24s) plans clipped to native joint limits; no future action or terrain domain input to learned predictor. All 9 branches retained per group; all-safe and all-risk groups never dropped. Source parent courses recorded whether second stage reached or not; parent numeric-invalid courses ineligible for branching (all 72 were valid here). No new risk model used for live action.

## Native data / fit
|Group split|Parent courses|Parent 2ms substeps|Carried SECOND groups|Branches|Safe / unsafe|Mixed / all-safe / all-risk|Branch substeps|
|---|---:|---:|---:|---:|---:|---:|---:|
|Train|34|179,907|101|909|628 / 281|7 / 66 / 28|94,860|
|Validation|14|83,438|30|270|215 / 55|4 / 21 / 5|29,194|
|Test|24|129,255|67|603|489 / 114|5 / 51 / 11|66,269|

17/7/12 distinct fresh layout seeds with two reference-course arms each. Source group domains train nominal4/low-friction50/mass-high23/strip-high7/combined17, validation 11/6/0/7/6, test 0/41/3/16/7. Missing nominal test and mass-high validation group coverage explicitly limit generalization. All 72 source courses were numerically valid; branch failures 444 clearance exits and six falls, no numerical-invalid branches. Total source + branch native 582,923 physics steps. Test peak total normal 1478.33N (simulated dynamics, not a hardware load); all contact/clearance/height/upright guards applied per substep. Branch useful iff full 12 safe controls, progress≥.02m, peak edge≤.79m and terminal upright≥.85. Only 1/7,1/4,2/5 mixed groups have such a useful option.

Train model is a small action-conditioned two-output MLP; equal 1200 updates and group sampling for state-only ablation. Each update 12 full random groups +12 full mixed groups, no class fabrication, no test calibration. Input contains no simulator friction/mass/height parameters (v31 comparator uses its original condition vector). Both weight hashes and loss curves in `fit.json`; exact archived train rows reused, without retraining, when report aggregation function reference was repaired after fit and before any heldout.

## Mixed-risk result
Metrics count highest 3 unsafe predictions per group. Forced safe count includes every group; abstention uses fixed predeclared risk score threshold (not calibrated), and progress regret charges unsafe/abstained zero progress credit. Table focuses on independent mixed groups; training success did not transfer.

|Split / method|Safe chosen / mixed|Useful chosen|Risk top3 recall|Risk top3 precision|Mean regret m|
|---|---:|---:|---:|---:|---:|
|Train fixed|5/7|0|37.93%|52.38%|.01503|
|Train frozen v31|3/7|1|17.24%|23.81%|.01542|
|Train action-conditioned|7/7|1|55.17%|76.19%|.00063|
|Validation fixed / geometry / CV|3/4|0|50.00%|41.67%|.03385|
|Validation frozen v31|3/4|0|60.00%|50.00%|.01608|
|Validation learned state-only|3/4|0|50.00%|41.67%|.03385|
|Validation learned action|2/4|0|40.00%|33.33%|.03547|
|Test fixed / geometry / CV|3/5|1|33.33%|33.33%|.02554|
|Test frozen v31|3/5|1|46.67%|46.67%|.02540|
|Test learned state-only|3/5|1|33.33%|33.33%|.02682|
|Test learned action|3/5|0|33.33%|33.33%|.03708|

## All-group test
|Method|Forced safe /67|Useful /67|Top3 risk recall|Mean regret m|Abstained /67|Safe after abstention / selected|
|---|---:|---:|---:|---:|---:|---:|
|Fixed|54|35|33.33%|.00987|0|54/67|
|Geometry|54|35|33.33%|.00987|18|42/49|
|Constant velocity|54|35|33.33%|.00987|27|39/40|
|Frozen v31|54|36|35.09%|.00609|29|38/38|
|State-only|54|35|33.33%|.01008|18|46/49|
|Action-conditioned|54|32|33.33%|.01133|3|54/64|

Action model accepts 10 unsafe selections after threshold; v31's proxy abstains much more and happened to select no unsafe under this particular heldout. Under mandatory ranking, learned model tied safe count but loses useful selections, risk recall and regret. The learned threshold is inadequate; 7 mixed train groups are sparse, 4 and 5 independent validation/test groups insufficient for robust conclusion. Both strict mixed-group gates fail (validation minimum5, safe improvement, risk recall and useful/utility retention), not promoted. Never represent selected safe branch feasibility as completed rescue or online policy success. Native branch truth directly measured, not predicted by v31.

## Reproduce
```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m training_public.terrain_branch_ranker_v38 --out /tmp/v38 --workers 3
python -m unittest discover -s tests -p 'test_terrain_branch_ranker_v38.py'
```
Artifacts `evidence/branch_ranker_v38/`: 23 exact compressed receipt files, all <880KB, group indexes contain compressed and uncompressed SHA256 plus exact byte ranges. No private inputs; raw numeric model checkpoints loaded only with allow_pickle=False. Test verifies all branch plan bounds, paired initial equality, split and count integrity, condition-parameter independence, exact archive metrics, two actual replays of one safe and one unsafe branch in same mixed test group. Same-machine replay matched exactly, archived physical metrics zero delta; cross-runner test retains fixed 1mm position/edge and 1N peak-force tolerances plus exact discrete status/substeps. **3/3 tests passed**.
