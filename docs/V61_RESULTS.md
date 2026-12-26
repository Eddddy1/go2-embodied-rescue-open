# v61: physically measured reference and visibility diagnosis

After v57/v60 failed to improve the frozen support classifier, change
the input sensing mechanism, not learned weights or classification
threshold. Preserve the exact v55 original sampling and ray stream;
additional measurements use separate per-scene/per-frame RNG streams.
All arms share physical pose, base two lateral fans, LiDAR, geometry
labels, and frozen v03 dual classifier.

Factorial interventions:
- Ground reference: nine independent downward rays across a 24×16 cm
  nominal footprint; median, ≥5 valid, MAD ≤4 cm; fall back to original
  three-ray reference when the new one is invalid. Recenter measured
  heights by difference of reference estimates before fusion; **no ray
  retargeting**, and clipped heights cannot recover lost extremes.
- Third view: hypothetical higher central mount (.26,0,.23)m in body
  frame, 486 actual ray queries aimed at the same target coordinates.
  Conservative original fusion treats observed high/low hazard as
  overriding near-ground. This is a virtual sensor, not verified Go2
  hardware placement, and is not an active moving camera.

Inspired by Fankhauser et al.'s
[Probabilistic Terrain Mapping for Mobile Robots with Uncertain Localization](https://www.research-collection.ethz.ch/items/563227f2-bb05-434b-8aef-1b001a9fdebc):
measure and characterize range/pose uncertainty rather than infer
unobserved support from confidence alone. No reproduction of their
probabilistic grid, covariance propagation, or real robot experiments.

48 independent new scenes (8 diagnostic,16 calibration,24 locked
test), 4,800 static poses, 14,400 corridor labels. **9,739,200 native
ray queries** = 7,363,200 original stream + 43,200 extra reference +
2,332,800 third view. No physics integration or training updates.
Truth base height is only an independent audit on accepted flat
prototype pose locations, not a model input or general rough terrain
reference ground truth. No data-dependent intervention settings.
