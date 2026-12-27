# v154–156 • Prospective sampled convex clearance, contact timing, and actuator limits

**9 cm isolated strip: still 0/56 strict endpoints.** The earlier independent
geometric proof was prospectively integrated as a separate research mode,
not the default. All 48 proof-mode normal-origin 9 cm trials truly released
the first FL transfer, compared with 0/8 original-gate trials. Every one
then stopped fail-closed at the FR transfer. For the known 5 cm strip, 8/8
paired old and 8/8 proof-mode runs finished with identical native all-leg
geometry tensor SHA receipts, actual support and all four event releases,
no nonfoot force or side load. Neither the full original course nor
hardware was tested.

| Cohort | Matched arms | Actual attempts | Native 2 ms steps |
|---|---|---:|---:|
| v154 9 cm design | 8 × (old, proof, proof+xz) | 24 | 52,320 |
| v155 9 cm descent | 8 × (proof, proof+1 tick drop) | 16 | 35,520 |
| v156 9 cm fresh test | 8 × (proof, proof+2 tick drop) | 16 | 35,520 |
| v156 5 cm regression | 8 × (old, proof) | 16 | 53,760 |
| Total | | 72 | 177,120 |

All 72 numerical-valid. 3,542,400 normal all-leg geometry queries.
24,864 per-leg native proof rows, 99,456 additional distance queries,
1,690,752 candidate-axis evaluations, no invalid proof, and independently
recomputed all stored primitive projections and AABB bounds from actual
center, rotation and size (max discrepancy <2e-16 m). 3,669 instances of old
AABB under 5 mm but certified lower bound >=5 mm; 2,349 native zero with
positive proof. 46/46 same-state early top-separation classifier decisions
accepted (92 clone forwards and distance calls separately). No gradient
updates, no full-course route attempts.

## Prospective transfer: proof and physical support are distinct

The 9 cm original second-strip shape is translated to center x=1.0,
half-length .22, height .09 for isolation. The near-side RL region .708 is
retained. The 5 cm original strip shape is x=1.0, half-length .23, height
.05. The 6.72 s native budget, 2 ms timestep, 24 ms MPC, 3 SQP/100 QP,
23.5 Nm/30 rad/s physical effort-speed envelope, force/fall/body/terminal
guards, original command and actual incoming support (three consecutive
>1 N samples, both incoming legs) are unchanged. The real 5 mm clearance
threshold and exact sphere edge, no unresolved early manifold/no side
predicates are unchanged. A different independently proved positive
nonfoot lower bound is used only in the candidate, alongside the existing
old AABB and corrected/literal decision states retained in each receipt.

For an actual event window, every native 2 ms sample from boundary−4 up to
the decision is mandatory (96 samples if release at +4; 108 if +5).
Unsupported primitives, invalid sizes/transforms, absent/nonfinite proof or
missing samples fail closed. The independent support bound of v153 is
retained, with floating-point conservative slack for both AABB and
projection. Actual sphere signed distance is used for the FL prefix
outside genuine inboard top contact; other crossing legs retain the
phase-specific exact edge and actual-contact conditions. This is a sampled
certificate, not a continuous-time safety theorem.

On v154 9 cm, frozen original gate 0/8 actual first release; independently
certified mode 8/8, +xz 8/8. Both proof modes confirmed actual support at
the first release. The change in actual control is therefore real, unlike
v153's observational 32/32. The next FR gate at stage 185 rejects every run:
8/8 proof clearance passes, **0/8 incoming pair load**. FR actual sphere
z at the last native sample is 23.568–30.652 mm (nominal contact radius
22 mm); +xz 26.443–33.975 mm. FR aligned actual frame minus next-stage
prediction z at the end is +2.983 to +10.711 mm for proof, +3.729 to
+14.178 mm for x+z. The FR exact edge minimum is 12.437 vs 10.934 mm,
not a geometry blocker under these two candidates. RR initial side loads
16 vs 20; proof continuations observe 38/40 RL side-loaded samples that
the original early stop cannot reach. This is not a zero-risk result.

## FR early descent is constrained by both actual clearance and motor envelope

A fresh v155 cohort isolates advancing only the **vertical** FR descending
reference by one 24 ms tick (forecasted consecutive trailing edge event;
unchanged horizontal reference, support-release deadline, stance schedule,
command or physical plant). It lowers the end-of-window sphere z from
23.564–30.670 to 19.348–26.435 mm, but actual FR load streaks remain
[0,0,2,2,0,0,0,0], so 0/8 actual support, 8/8 certificate, 0/8 endpoints.
Minimum sphere edge 12.435→12.323 mm. This is a real negative endpoint result.

With a second tick advanced in a new v156 cohort, 2/8 reach the genuine
incoming load condition (streaks [0,0,4,4,1,1,2,2]) but those are the two
low-friction runs with unacceptable exact FR sphere edge distance
down to −1.868 mm; 6 FR side-loaded samples occur. On the other six,
clearance passes but real load does not. **No joint clearance-and-load
success**, no actual FR release, 0/8 endpoints. No promotion or third-tick
blind advance. The physical guard and proof correctly rejected the unsafe
counterexample.

The archived native request/applied vectors expose an important mechanism:
actual motoring torque is limited by the existing speed-dependent envelope
(not just the scalar 23.5 Nm). In the entire observed stage 177–184
descend interval, old timing proof on design: 78 clipped FR calf channel
samples, all at stage181; largest loss 2.453 Nm. A representative request
19.469 at +8.276 rad/s is applied 17.017 Nm, matching
23.5*(1−8.276/30). One-tick advance shifted 72 clips to stage180, largest
2.216 Nm. A two-tick advance shifted clipping to stage179:
90 thigh + 64 calf samples =154, largest 4.281 Nm. Thus an earlier
reference is not an unconstrained earlier physical landing. We do not
attribute failure solely to saturation: support allocation, actual root
motion, contact compliance, swing trajectory and coupled tracking remain
potential causes. Thresholds have not been relaxed.

## 5 cm paired regression

Frozen original 5 cm region+contact-resolved controller vs prospective proof
on 8 independent paired normal starts (four domains, two poses):
8/8 vs 8/8 original strict endpoint; 32/32 vs 32/32 actual correct
incoming-pair release; 8/8 identical ordered all-leg raw/AABB native tensor
SHA; zero actual nonfoot force/side loads, flags 34/2240 both. Old corrected
gate passed 32/32, but older literal no-negative-early predicate passed
only 22/32 event receipts in each arm. Keeping the distinction avoids
claiming a correction satisfied an older observation classifier.
This is parity on the frozen known-geometry fixture only.

## Next work

Stop advancing descent by more ticks. The new measured FR vertical deficit
and speed-envelope clipping suggest a more directly grounded comparison:
inspect SSQP v0.3's actual planner effort/velocity bounds and model torque
prediction against the physical 23.5/30 map, then compare frozen proof
against a planner that accounts for the true effort envelope without raising
actual authority or altering the 5 mm/contact/terminal budget. Only
introduce conservative planner restrictions (or properly verified
stagewise torque-velocity coupling); no external forces, no torque increase.
Log predicted feedforward/PD requests and applied caps explicitly, separate
planner/reference failures from actuator tracking. Test on known 5 cm and
fresh 9 cm, stop if no feasible transfer. Neither local partial success nor
safety proof at sampled instants qualifies the original course.

## Reproduction

Pinned SSQP v0.3 and environment/assets as in v150. Preserve archived
negative cases and old-gate diagnostic alongside certified receipts.
```bash
python -m training_public.terrain_certified_transfer_v154 --upstream ../ssqp_upstream --cache ../.asset_cache --split design --shape nine --variants old proof proof_xz --out evidence/terrain_v154_design
python -m training_public.terrain_certified_transfer_v154 --upstream ../ssqp_upstream --cache ../.asset_cache --split validation --shape nine --variants proof proof_drop --out evidence/terrain_v155_validation
python -m training_public.terrain_certified_transfer_v154 --upstream ../ssqp_upstream --cache ../.asset_cache --split test --shape nine --variants proof proof_drop2 --out evidence/terrain_v156_test
python -m training_public.terrain_certified_transfer_v154 --upstream ../ssqp_upstream --cache ../.asset_cache --split parity --shape five --variants old proof --out evidence/terrain_v156_parity
python -m training_public.terrain_certified_audit_v156 evidence/terrain_v154_design evidence/terrain_v155_validation evidence/terrain_v156_test evidence/terrain_v156_parity
python -m unittest discover -s tests
```
Original paper context: [Terrain-Aware Whole-Body MPC](https://arxiv.org/abs/2612.38079),
[SSQP source v0.3](https://github.com/upatras-lar/ssqp/tree/v0.3).
No reproduction of the paper's reported real-robot pallet results.
