# v49: native approach-window diagnosis

Motivation: after v48 partially restores support but leaves excessive nonfoot
contact, move the intervention from post-snag to an earlier actual stance.
The frozen v37 reverse baseline is rerun from 18 fresh normal origins
(shared with v50's development batch). 12 reach the second phase and all
12 show a first measured nonfoot load ≥12 N. Ten have 5/10/20 complete
20 ms control windows before this first crossing. Across these ten,
5 experience ≤2 loaded feet in each window; ≥0.2 m/s maximum loaded-foot
slip occurs in 7/10 (100 and 200 ms) and 9/10 (400 ms). The median maximum
pre-onset nonfoot force is zero. These are conditional descriptive windows,
not a calibrated risk classifier, no independent discrimination measured.
The baseline courses and substeps are counted once as development in v50.

Inspired by measurable contacts and short-horizon stabilization
([Zhang et al.](https://arxiv.org/abs/2612.40524)) and strict separation of
source and unseen terrain adaptation ([Wang](https://arxiv.org/abs/2612.40820)).
MimicNow ([paper](https://arxiv.org/abs/2612.39768)) motivates acquiring
physically verified references, not training on imagined success.
We neither reproduce these papers nor infer their success rates for Go2.

Raw baseline traces and window summaries:
`evidence/early_contact_v49/train_old_reverse.json.xz` and
`approach_diagnosis.json`. Current simulator ground rays and contact forces
are measured within MuJoCo, not a validated real hardware estimator.
