# v0.11 — motion primitives, learned turn control, contact-aware braking

Simulation-only experimental branch extending v0.10. **Qualified isolated turn skill, but no default/route/hardware promotion.** No private repository material and no external raw model tensors included.

## 1. Learn the actual motion response before commanding a route

New 55D 0.2 second predictive MLP, 76 disjoint native episodes, 1,064 aligned response windows (560 train, 224 validation, 280 test), 125,400 native 2ms physics substeps, 1,800 supervised updates. Heldout mean planar endpoint error from nominal kinematic integration **4.121→0.810cm**, test yaw delta MAE .0365→.00861rad. Gait remains frozen; learned model chooses bounded command lattice, not joint actions.

The initial all-skills adapter passes validation 10/12→12/12 but test20/24→22/24 with straight8→6/8, failing subgroup gate. Freeze turn-only intervention and check entirely new cohorts (not the same test reused).

| New independent isolated task | Analytic | Learned turn-only |
|---|---:|---:|
| Validation all | 10/12 | 12/12 |
| Test all | 19/24 | **23/24** |
| Turn | 4/8 | **8/8** |
| Straight | 7/8 | 7/8 |
| Brake | 8/8 | 8/8 |
| Test falls | 1 | 1 |

Nonturn paired physics traces exactly identical, including existing straight fall. Both independent gates pass for this isolated turn intervention. In a subsequent new 12-pair, continuous turn→straight→brake sequence, 6/12→12/12 with no falls or exits. This unlocks a real obstacle diagnostic, not global promotion.

[Full motion-model card](TERRAIN_MOTION_MODEL_V11.md) · [4.4 s actual matched heldout turn replay](../assets/terrain_turn_v11_demo.mp4) · [numeric model](../models/terrain_motion_model_v11.npz) · [data](../datasets/motion_model_v11).

## 2. Original unchanged physical obstacle route

Eight fresh no-push pairs in the original tall-box geometry, known map, ideal odometry, finite primitive path planning, continuously advancing physics and actual 2ms force contact checks. Both arms now avoid falls and corridor exits; the turn-only arm advances farther but incurs a physical obstacle contact:

| Original no-push route | Complete | Falls | Exits | Contact stop | Mean final world X |
|---|---:|---:|---:|---:|---:|
| Analytic primitives | 0/8 | 0 | 0 | 0 | .633m |
| Turn-only learned | 0/8 | 0 | 0 | 1 | .951m |

No route promotion or safe hardware claim. [Complete paired trajectory receipts](../evidence/terrain_turn_route_v11.json.gz).

Independent deterministic primitive experiment (52 additional native trials, distinct seeds): negative turns plateau around .15rad error, original direct straight6/6, zero gait brake6/6, naïve standing PD interpolation0/6. The separate deterministic sequence gate fails; original geometry route was not run in that experiment. It supports selecting the established zero-command gait braking, not forced posture interpolation. [Primitive ablation](TERRAIN_PRIMITIVES_V11.md).

## 3. True contact-mediated braking during recovery

Two independent engineering controller grids, 34 candidates, 646 actual training rollouts, 142,120 actual control updates / 1,421,200 native 2ms steps, 100 newly generated walking-fall attempts (97 eligible). Same native physics, initial state and frozen v06 prior, no pose reset or external wrench during recovery. Capture-point foot target and negative-velocity native gait grid; separate earlier contact Jacobian-transpose velocity feedback mapped to bounded actual joint torques via measured loaded feet.

| Fresh negative-direction subset | Capture-point baseline | Capture-point chosen | Early torque baseline | Early torque chosen |
|---|---:|---:|---:|---:|
| Mean peak displacement (m) | 1.0231 | 1.0037 | 1.0433 | **.9902** |
| First upright horizontal speed (m/s) | 1.0828 | 1.0897 | 1.8752 | **1.7021** |
| Additional excursion after upright (m) | .1560 | .1403 | .2603 | .2327 |
| Controller activates before .65m crossing | — | 0/7 triggered | — | **10/12** |

The early torque controller actually brakes before peak crossing in most negative cases and produces 1,679 native substeps of nonzero additional actuator torque. Nevertheless each fresh test is strict 11/24 versus baseline11/24; negative0/12, both validation/test gates fail, no promotion. Torque caps represent requested foot force mapped to actuators, not guaranteed measured ground reaction. Two frozen candidate test outputs exactly replay. 19 actual selected train braking-entry states captured post-selection (not used for fitting/tuning). [Full recovery model card](terrain_contact_brake_v11_model_card.md).

## Next priorities

1. Improve actual obstacle bypass finite motion primitive execution around measured body clearance, especially turning angles outside isolated ±.70rad and stopping at intermediate waypoint. Preserve successful turn-only component, control speed/target arrival and collisions. Compare learned controller against nonlearned on original geometry; do not substitute easier course.
2. Use early contact-mediated braking as research basis: change skill from quasi-static posture to foot contact timing/velocity reduction under actual actuator bounds. Use pre-cap contact availability and genuine training-entry state data; measure pathwise peak and terminal stance separately. None of this is hardware safety certification.
