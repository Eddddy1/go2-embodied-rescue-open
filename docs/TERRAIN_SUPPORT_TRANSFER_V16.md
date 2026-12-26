# v0.16 supplemental explicit support-weight-transfer diagnostic

Separate from the locked initial v16 trained classifier. The original
third-strip terrain and tall obstacles are unchanged; unlike initial v16 this
cohort seeks only native settled four-foot support, **not** a positive-demand
stagnation onset. Pre-time-zero generated entry pose penetration correction,
then native settle; no pose/state change during execution.

Both arms use the analytic leg/profile selector. Transfer adds 20 controls
of explicit body-weight transfer toward the centroid of the other three
feet. A bounded virtual support-foot error is computed from measured
root displacement (not an external force or a root target assignment);
DLS joint commands physically realize it, while a single swing-foot
target follows lift/reach/lower. Residual bounds are increased in this
simulation diagnostic. Two development candidates tested shift .045/.065m,
joint corrections bounded ±[.32,.62,.70]/±[.42,.72,.80] rad per leg.
Development selection fixed before val/test: .045m and first limits.
All original strict native AABB/contact guards, phase criteria and
continuation retained. No new model is trained in this supplemental
diagnostic; initial v16 learned classifier remains unchanged.

| Cohort | Original analytic | Transfer analytic |
|---|---:|---:|
| Validation supported onsets | 5/8 | 5/8 |
| Validation strict success | 0/8 | 0/8 |
| Test supported onsets | 4/10 | 4/10 |
| Test strict success | 0/10 | 0/10 |

Conditional validation mean maximal foot lift .01759→.05161m,
unload 0/5→3/5, but forward reach 0/5 both and mean maximal forward
motion .03388→.00715m. Original validation fell1; transfer fell0.
Conditional test mean maximal foot lift .00237→.03154m, unload
0/4→1/4, max observed lift .09839m in transfer; no reached/recontact
success. Test mean maximal forward motion .00336→.00508m. Transfer
introduces one body-clearance exit vs zero baseline, so safety regresses.
Both strict gates fail. The diagnostic suggests weight transfer can help
unloading, but controlled forward placement and stable recontact remain
unresolved. No success demonstration, promotion, or complete route claim.

48 fresh native trials (12 dev, 16 validation, 20 test), traces in
`evidence/terrain_support_transfer_v16.json.gz`.
Reproduce:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m training_public.terrain_support_transfer_v16 --cache /path/to/dedicated_assets --reference-cache /path/to/dedicated_assets/rough_reference_v04 --output /tmp/transfer_v16 --workers 2
```
