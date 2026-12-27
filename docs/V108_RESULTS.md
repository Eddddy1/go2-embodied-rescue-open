# v106–108: Native counterfactual lateral response

**Experimental, not promoted.** Parent experiment v105-overlap-response
(03027bccc6bd34a894528dfd7724fb690df67d9f). Civilian disaster-rescue
simulation only. No hardware validation or claimed reproduction of
prior work. Inspired by the separation of execution response and local
planning in [quadruped adaptation](https://arxiv.org/abs/2612.40820)
and the closed-loop tracking prior in [PPATO](https://arxiv.org/abs/2612.41247);
neither is reproduced.

## v106: Controlled, same-state branches

During a real normal-origin frozen v32 first prefix, sample up to five
states while the collision envelope overlaps the first tall box and
forward demand exceeds 0.30 m/s. At least 36 traversal controls separate
samples. Copy the **whole MuJoCo MjData**, not just pose and velocity:
integration state, warmstart, derived contact fields, time, action
history, counters and RNG-bearing Python attributes. Read-only model
and deterministic ONNX sessions are shared; contact scratch is
reconstructed. No branch writes to the parent or its model.

Each sampled state receives four offline actual native continuations:
zero, negative and positive world-lateral offset of 0.055 m/s for
two 20 ms controls, and an exact duplicate zero. All then use the same
constant original command for the remaining three controls; each branch
stops on the original collision/fall/clearance gate. Because the initial
heading is used to transform offset to body coordinates, the imposed
command has a fixed body-frame increment, not a guaranteed world velocity.
Duplicate receipts must match exactly, and the identical-command first
tick must match the live parent next integration signature. The parent
normal route is never reset or advanced by counterfactual execution.
Archive fields include full setup, seed, start/parent/branch integration
signatures, measured state, foot loads/slip, signed command and outcome.

| Stage | Normal-origin route attempts | Valid routes | Original course steps | Offline short branches | Branch steps |
|---|---:|---:|---:|---:|---:|
| v106 first-prefix design | 20 | 20 | 79,267 | 308 | 15,344 |
| v107 first-prefix validation | 16 | 15 | 64,780 | 248 | 12,400 |
| v108 full route test | 64 (32 paired layouts) | 64 | 342,992 | 520 | 25,792 |
| Total | **100** | **99** | **487,039** | **1,076** | **53,536** |

Total physical native substeps = **540,575**, of which 53,536 are
additional short branches rather than routes. All 1,076 short branches
were numerical-valid; 12 stopped physically (not censored as successful).
One validation route, seed 107043, had a 751,047 N aggregate numerical
artifact later in its route, retained as invalid. Its branch-level
validity is handled independently. All 269 sampled states had exact
duplicate and live first-tick parity. No gradient updates or new weights.

## v107: Local admission (not a claim of useful control)

The positive-minus-negative offset displacement estimates direct response
under fixed short commands rather than an observational regression.
The prior frozen policy's original terminal/route controller remains intact.

| Split | Complete valid triplets | Positive lateral delta >0.1 mm | Improving terminal minimum margin >0.1 mm | New adverse branch |
|---|---:|---:|---:|---:|
| design | 76/77 | 71 | 53 | 0 |
| validation | 62/62 | 56 | 46 | 0 |
| held-out frozen test | 128/130 | 120 | 80 | 0 |

Admission was locked before validation: every domain needs at least eight
complete triplets, 80% positive response, 70% minimum-margin improvement
and no new adverse physical branch. Validation met these thresholds;
candidate treatment therefore qualified for **independent testing**, not
promotion. Critically, this rule screens directional consistency, not
practical effect size. The test margin improvement fraction is only 62.5%.

## v108: Independent route and magnitude audit

On held-out frozen test, median positive-minus-negative displacements at
20/40/60/80/100 ms are **0.030 / 0.103 / 0.189 / 0.282 / 0.356 mm**.
The median signed command integral is 4.4 mm for the difference between
the two pulses; measured displacement reaches 8.09% of that reference
after the 100 ms observation. This is a finite-horizon descriptive response
ratio, not the steady-state gain or proof of a fixed delay. Test 10/50/90%
displacement quantiles: 0.147/0.356/1.028 mm. Median closest-margin gain
of its inward treatment is only 0.141 mm. Direction is identifiable, but
the effect is small compared with centimeter-scale margin failures.

Descriptive stratification (no randomization of contact state): in the
test branches, two-or-fewer loaded feet have median ratio 6.88% (88)
versus 11.96% (40) for at least three; slip below 0.2 m/s has 9.06% (92)
versus 7.06% (36) at higher slip. In validation the ordering across support
count is reversed (9.17% vs 7.05%). These observations do not prove a
contact-count or slip causal mechanism, nor justify a hard gate by that
variable.

The live candidate uses only measured current margins, direction of
lateral motion, measured support/slip/upright and current command; it
never accesses branches or future labels while running. It applies a
bounded two-tick correction using live original commands, separated
by a cooldown. This is not the constant-command branch protocol and
must be judged on its actual course outcomes.

| 8 paired full routes per domain | Frozen first qualified | Pulse first qualified | Frozen goal | Pulse goal |
|---|---:|---:|---:|---:|
| nominal | 4 | 4 | 1 | 1 |
| low friction | 5 | 5 | 3 | 3 |
| high mass | 2 | 2 | 1 | 1 |
| combined | 1 | 1 | 1 | 1 |
| total | **12/32** | **12/32** | **6/32** | **6/32** |

All six original valid complete successes were retained; no new success
gained. Candidate activated 40 controls across 16 routes; other 16 had
exactly identical first prefix trace hashes. Total contacts 9→9,
exits 15→14, **falls 1→2** (combined seed 108066: baseline body clearance
exit, candidate falls). No reduction of actual failures; safety
non-regression fails in combined domain. **No promotion.**

### Research decision

This gives a stronger result than observational v105: signed perturbation
has a measurable but attenuated short-horizon effect, and directional
qualification does **not** imply course gains. The next question is whether
control response occurs on a longer, gait-phase-related time scale
or is fundamentally weak even without contact complexity. Test actual
paired modest held commands over 200–400 ms and phase stratification,
first independent flat vs real obstacle overlap comparisons, with
predeclared meaningful margin/response threshold and no widened guards.
Do not just amplify the impulse. If response remains weak or causes
instability, stop lateral-command micro-corrections and investigate a
different low-level architecture or separate feasible physical primitives.

## Reproduction

```sh
python -m benchmark.fetch_assets
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m training_public.terrain_counterfactual_v106 --out training_runs/counterfactual_v106 --workers 6
python -m training_public.terrain_counterfactual_audit_v108 --out training_runs/counterfactual_v106
python -m unittest discover -s tests -p test_terrain_counterfactual_v106.py -v
```

Raw receipts, admission, decision, and posthoc descriptive audit are in
`evidence/counterfactual_v106/`. Independent test seeds are not used to
change the candidate. No additional physical steps are counted for the
posthoc audit.

### Cross-runner CI follow-up

The first remote training CI (52115946027) had one failure in the **prior
v105 archive test**: recomputed validation alert threshold differed from
the saved threshold by about 7e-18 m (one floating-point ULP). All three
new v106 tests passed. A follow-up makes threshold replay comparison
absolute-tolerance 1e-12 m and handles equivalent boundary scores
inclusively; retains the archived threshold, exact validation target
count, exact confusion matrices and all physical control thresholds.
No experiment is rerun or relabeled.
