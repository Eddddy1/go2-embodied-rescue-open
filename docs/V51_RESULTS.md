# v51: locked independent pre-snag test

Frozen **early_strict**, matched normal origins and identical first-stage trace
hashes. Unchanged whole-course gate.

Validation: 36 courses; 206,369 native steps; 12 common valid unique seeds.

| Arm | Goal | Exits | Falls | Contacts | Valid | Early intervention | Early LIFT | Early strict step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| old_reverse | 2/12 | 5 | 1 | 2 | 12 | 0 | 0 | 0 |
| v40 | 1/12 | 6 | 1 | 2 | 12 | 0 | 0 | 0 |
| early_strict | 2/12 | 6 | 1 | 1 | 12 | 3 | 2 | 0 |

Independent test: 72 courses; 365,919 native steps; 24 common valid unique seeds.

| Arm | Goal | Exits | Falls | Contacts | Valid | Early intervention | Early LIFT | Early strict step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| old_reverse | 1/24 | 10 | 1 | 8 | 24 | 0 | 0 | 0 |
| v40 | 2/24 | 13 | 1 | 7 | 24 | 0 | 0 | 0 |
| early_strict | 1/24 | 14 | 1 | 8 | 24 | 3 | 2 | 1 |

Total v49–51: 180 native normal-origin courses and **994,327 actual
2 ms physics substeps** (v49 uses the same baseline courses and is not
double-counted). All 180 courses numerically valid. Gate: **False**.
No default promotion, no learned checkpoint.

Independent seed 51203 is a genuine active early strict local success:
actual lift 0.12845 m, reach 0.06137 m, 106 controls, loaded dwell; later it
hits the tall obstacle with measured 203.77 N at 16.732 s, 1.712 s after
strict step finish (15.020 s). This is not full-course success. v40 itself
succeeds on two strict local test steps including 51223 (full goal),
where early mode does not; the resulting goal/safety regression rejects
this candidate. Three early test interventions, one strict local, zero full goal.

Next: keep the earliest step as a diagnostic reference, but use actual
physical local success receipts to investigate post-step handback and
corridor retention before further policy training. Compare the native
post-step velocity/foot-load/body-envelope transient and conservative
settle/handoff variants on fresh normal origins, not resetting the robot
after a local step. A safe transition must also respect original
end-to-end goal and risk gates. If it does not improve, stop this strategy
family and switch to a materially different terrain approach.

Reproduction:

```bash
python -m training_public.terrain_early_contact_v49 --out evidence/early_contact_v49 --workers 3
python -m unittest tests.test_terrain_early_contact_v49 -v
```

See [v49 approach audit](V49_RESULTS.md), [v50 calibration](V50_RESULTS.md)
and complete raw traces in `evidence/early_contact_v49`.
