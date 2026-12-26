# v0.7 broader terrain transfer: frozen policies on a locked new cohort

The previous 15/15 decoupled-reference result was a small cohort on four rigid transverse strips. This evaluation widens the stress space **without any tuning**: five predeclared families × eight fresh seeds (7501–7548), five unchanged policy arms = 200 native runs.

- Legacy irregular retention, separately rotated and varied rigid strips.
- Offset blocks: narrower staggered static raised boxes, both obstacle bypass and stepping.
- Inclined strips: rigid boxes rotated in pitch/roll, tops inclined and intersecting plane; not loose stones or validated ramps.
- Low traction: sliding friction of native ground and robot contact geometries reduced to a sampled .22–.45; not a measurement of real soil friction.
- Noisy rays: 3.5 cm Gaussian simulated height-ray noise and 8% dropout replaced by nominal plane assumption; deterministic per seed and time, no proprioceptive noise. Frozen 45D actor has no terrain scan by definition.

Native geometry, friction, initial full qpos/qvel arrays were hash-matched across every arm for each family/seed. Same start, strict course completion/exit/fall/stall criteria as v0.6, ideal simulator pose/proprioception. No selection or training on this cohort. New seeds are not a statistical guarantee of real-world robustness.

| Unchanged arm | Success / 40 | Falls | Exits | Stalls | Timeouts |
|---|---:|---:|---:|---:|---:|
| 45D frozen | 7 | 24 | 0 | 9 | 0 |
| 235D terrain reference | 15 | 13 | 8 | 4 | 0 |
| v0.5 decoupled guidance reference | 23 | 11 | **0** | 6 | 0 |
| v0.5 combined decoupling + residual | **26** | **5** | 3 | 5 | 1 |
| v0.6 contact-risk residual | 24 | 11 | **0** | 5 | 0 |

The decoupled arm maintains no corridor exits and improves completion over frozen, including **8/8** noisy-ray conditions. Yet inclined strips introduce 2 falls vs zero in original reference. Combined v0.5 has highest completion and fewest falls, but three exits compared with baseline zero. Contact-risk v0.6 also achieves 8/8 noisy-ray tests but per-family safety regression persists. None meets the strict all-family gate against both comparison references. **No default promotion.** A small 15/15 prior retention cohort does not predict broader terrain performance.

[Raw matched geometry and trial receipts](../evidence/terrain_generalization_v07.json) · [Predeclared configuration](../configs/terrain_generalization_v07.json).

```bash
python -m pip install -r requirements-residual.txt
python -m benchmark.fetch_assets
python -m training_public.terrain_generalization_v07 --output training_runs/terrain_broad_v07.json
```

Simulation only. The source 235D policy remains external and separately pinned; no physical safety claim.
