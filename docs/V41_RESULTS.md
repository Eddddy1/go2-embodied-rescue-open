# v41 — measured contact and short-horizon stability forecasts for branch ranking
 
**Status: trained, independent evidence improved some decisions, strict gate failed; no online use.** Motivated by [Zhang et al. contact/stability decomposition](https://arxiv.org/abs/2612.40524) and [Wang short-horizon action selection and tracking-error analysis](https://arxiv.org/abs/2612.40820), not a reproduction of either staircase paper. In v38 simple direct risk training overfit a few mixed-risk groups. Here we learn temporal contact/stability auxiliaries on actual v39 carried SECOND states and compare them with a matched architecture/direct supervision, frozen v38/v31 and fixed/geometry/CV ranking. No oracle domain/physics metadata in the new learned model; pose/envelope and actual contact observation are simulation proxies, hardware sensing not verified. Original v31 receives its legacy simulator condition vector as a privileged comparison.
 
## Native data
Normal-origin fresh v39 v32_lower / v32_recovery source courses, deterministic measured SECOND-state sampling (up to 12 per course), same 9 v38 known-action plans, 12×20ms nominal branch horizon, actual 2ms native guards. Separate layout-seed groups, combined family reserved for test, fixed/irregular terrain parity covered. No source pose edits, no future oracle plan. Actual carried integration state and preceding 12 issued action/observed feature/command history archived; both source arms retained even when trajectories identical. Sources failing before SECOND yield zero carried samples but remain in source denominators. Numeric-invalid parent sources ineligible for branch construction (all receipt outcomes retained). 
   
|Split|Parent courses (numeric valid)|Native parent steps|Groups (unique exact state/history keys)|Branches|Safe / unsafe|Mixed / all-safe / all-risk|Native branch steps|
|---|---:|---:|---:|---:|---:|---:|---:|
|Train|38 (38)|228,570|130 (101)|1,170|1,104 / 66|5 / 119 / 6|135,445|
|Validation|20 (19)|133,832|85 (63)|765|694 / 71|1 / 77 / 7|88,193|
|Test|34 (32)|224,359|148 (109)|1,332|1,277 / 55|5 / 139 / 4|156,478|
   
Total **92 parent courses, 3,267 actual branch simulations and 966,877 native physics substeps**. Train unsafe outcomes57 exits,9 contacts; val71 exits; test34 exits,21 contacts. No numerical-invalid branches. Source numeric-invalid: val411001 recovery peak651,132.9N, test412041 both source arms peak651,262.4N (numerical artifacts, not physical hardware loads); all counted in parent-course attempts, no corrupted snapshots used. Mixed groups sparse (5/1/5) across only 3/1/3 layout seed clusters; repeated source arms highly correlated. Train actual safe-label fraction94.36%, not balanced independent sample counts. Actual measured contact and event labels22,252, positive9742. Train 1600 optimizer updates per arm, same group sequence, 50% mixed oversampling. Candidate action-conditioned auxiliaries predict load contact at 4/8/12 controls, whole-horizon unload/contact-on, and executed tracking error, edge, minimum upright, slip and progress; censor masks at early stops. Model card specifies input/loss details.
 
## Independent ranking outcomes
Mixed-risk cases are genuinely measured groups where at least one safe and unsafe plan exists. "Useful" requires actual safe full horizon, ≥2cm forward, max edge≤.79m and terminal upright≥.85. Test mixed contains 3 oracle-useful groups. Forced ranking and abstaining policy evaluated separately. All scored plans are real simulations, not world-model predictions or deployment.
 
|Split / method|Forced safe / mixed|Useful|Risk top3 recall|Precision|Progress regret m|
|---|---:|---:|---:|---:|---:|
|Train frozen v31|4/5|3|25.00%|20.00%|.02183|
|Train frozen v38 action|3/5|0|50.00%|40.00%|.04150|
|Train direct|5/5|3|58.33%|46.67%|.00126|
|Train contact|5/5|3|58.33%|46.67%|.00226|
|Val all methods|0/1|0|25–37.5%|66.7–100%|.08188|
|Test fixed / geometry / CV|2/5|0|42.11%|53.33%|.03030|
|Test frozen v31|5/5|2|52.63%|66.67%|.00485|
|Test frozen v38 action|4/5|0|42.11%|53.33%|.04039|
|Test direct|3/5|2|36.84%|46.67%|.00058|
|Test contact|5/5|2|42.11%|53.33%|.00433|
 
Test mixed contact improves safe selected vs direct+2 and v38 action+1, ties privileged v31. Test mixed risk-ranking recall below v31 (42.11% vs52.63%), despite similar safe-choice counts. Layout-cluster paired bootstrap (1000 deterministic draws; only three seed clusters) contact minus v38 action safe-rate +.20, 95% interval [0,1]; direct +.40 [0,1]; v31 0 [0,0]. The v31 regret difference −.000517m, interval [−.003293,+.003999]. These sparse-cluster intervals are not evidence of significant generalization; validation only one mixed seed gives degenerate interval, no inferential strength.
 
|All-group test method|Safe /148|Useful /148|Risk top3 recall|Abstained|Safe after abstention / selected|
|---|---:|---:|---:|---:|---:|
|Fixed|141|101|36.36%|0|141/148|
|Geometry|141|101|36.36%|56|88/92|
|CV|141|101|36.36%|65|81/83|
|Frozen v31|144|103|40.00%|61|87/87|
|Frozen v38 action|143|97|36.36%|7|137/141|
|Direct|142|104|34.55%|3|140/145|
|Contact|144|108|36.36%|2|142/146|
 
Contact model accepts 4 unsafe plans under threshold. v31 abstains much more, happens to accept no unsafe plans on this test. Combined family unseen during fit: six normal-origin parent attempts, only eight carried groups from one seed; all 72 branches safe, no discrimination/unsafe generalization evidence. Contact model gets8/8 safe/useful choices vs v31 8/8 safe,6/8 useful, but no risky case tested on this family. No safety certification or complete task success claimed. Val failure, test ties v31 safe with inferior risk recall/interval lower bound zero, gate failed. 
 
## Auxiliary forecasts and trivial persistence diagnostic
|Metric|Train contact|Validation contact|Test contact|Test persistence|
|---|---:|---:|---:|---:|
|Load contact F1 @4 controls|.936|.868|.807|.869|
|Load contact F1 @8 controls|.935|.865|.793|.835|
|Load contact F1 @12 controls|.926|.842|.792|.788|
|Unload F1|.542|.134|.278|—|
|Contact-on F1|.679|.412|.382|—|
|Joint target tracking RMSE forecast MAE rad|.0290|.0477|.0373|.0498|
|Peak envelope edge MAE m|.0528|.0775|.0819|.0155|
|Minimum upright MAE|.0697|.0713|.0941|.0185|
|Peak slip MAE m/s|.1358|.2376|.2645|.2112|
 
Persistence added as posthoc descriptive forecast comparator only, not gate/model selection; learned contact prediction improves longer-horizon F1 slightly and tracking forecast, but short-term contact and stability metrics mostly lose to persistence. Direct ablation's contact/stability head is unsupervised, so its raw auxiliary outputs are not a meaningful baseline. Contact-on means unloaded→loaded transition, including recontact. No claim of reproduced paper F1.
 
## Reproduction and checks
```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m training_public.terrain_contact_ranker_v41 --out /tmp/v41 --workers 3
python -m training_public.terrain_contact_persistence_v41 --archive /tmp/v41
python -m unittest discover -s tests -p 'test_terrain_contact_ranker_v41.py'
```
Data in `evidence/contact_ranker_v41/`; lossless compact shards with exact compressed/raw/per-group SHA256 and index offsets, full parent receipts and rankings, model fit curves and paired CI. Holdout models frozen before any validation/test; NPZ safe numeric checkpoints only. Actual safe/unsafe branch replays repeated and match archived physical metrics exactly on current runner, with fixed cross-runner 1mm position/edge and 1N peak force bounds + exact discrete outcome/step checks. **3/3 targeted tests passed**. No broader full CI or hardware validation asserted.
