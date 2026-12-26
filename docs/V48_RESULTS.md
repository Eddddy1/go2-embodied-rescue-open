# v48: locked independent route validation

Frozen new candidate: **replant**. Matched original reverse, v40 and
v43 center comparator, identical normal-origin first-prefix behavior.
No physical state reset or cherry-picked successful start.

Validation: 48 courses, 316,800 native 2 ms substeps, 12 common valid unique seeds.

| Arm | Goal success | Exits | Falls | Contacts | Valid | Actual plans | 6-control replant | LIFT | Strict step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| old_reverse | 4/12 | 5 | 0 | 1 | 12 | 0 | 0 | 0 | 0 |
| v40 | 3/12 | 6 | 0 | 1 | 12 | 0 | 0 | 0 | 0 |
| center | 3/12 | 6 | 0 | 1 | 12 | 0 | 0 | 0 | 0 |
| replant | 3/12 | 6 | 0 | 1 | 12 | 0 | 0 | 0 | 0 |

Independent test: 96 courses, 519,825 native 2 ms substeps, 23 common valid unique seeds.

| Arm | Goal success | Exits | Falls | Contacts | Valid | Actual plans | 6-control replant | LIFT | Strict step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| old_reverse | 3/24 | 11 | 1 | 3 | 23 | 0 | 0 | 0 | 0 |
| v40 | 3/24 | 12 | 1 | 3 | 23 | 0 | 0 | 2 | 0 |
| center | 3/24 | 13 | 1 | 3 | 23 | 0 | 0 | 2 | 0 |
| replant | 3/24 | 12 | 1 | 3 | 23 | 1 | 0 | 2 | 0 |

Total v46–48: geometry-only diagnosis of 20 historical intervention records
(no new physics counted) plus 234 native courses, **1,349,130 actual 2 ms
substeps**. Strict original all-attempt and common-valid goal and risk
promotion gate: **False**. Experimental branch; default unchanged.

Reproduction with locked assets:

```bash
python -m training_public.terrain_support_replant_v46 --out evidence/support_replant_v46 --workers 3
python -m unittest tests.test_terrain_support_replant_v46 -v
```

Sources: [physical support diagnosis and paper references](V46_RESULTS.md),
[calibration](V47_RESULTS.md); full raw traces and summary under
`evidence/support_replant_v46`.

## Active intervention analysis (fresh locked seed 48221, low friction)

The candidate is physically applied for 70 controls, not merely a fallback.
Its selected replacement foot moves close to the intended point: final XY
error 0.01227 m, measured load 47.42 N; actual other-foot triangle grows
from 0.02518 to 0.03961 m² and all three other feet bear load at the final
control (v40 and center finish PREPARE with just one other loaded foot).
However, nonfoot normal load remains 81.42 N, above the unchanged 12 N
limit. No six-control strict replant, no LIFT, all four matched runs time out.
This is physical partial feasibility, not safe recovery or navigation gain.

Validation proposes no physically eligible relocation. Test proposes one
in five attempted interventions. Neither geometric screening nor longer
preparation removes the snag with adequate reliability. The next three
stages should move intervention earlier: measure the approach window
before nonfoot load rises, separate prediction of support loss from action
selection, and test an earlier bounded approach policy on new seeds with
unchanged physical safety and goal gates. Do not train a neural ranker on
two proposal seeds and zero accepted local reference successes.
