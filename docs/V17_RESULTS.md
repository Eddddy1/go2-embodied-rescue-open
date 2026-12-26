# v0.17 — measured contact-specific snag release

This independent module follows the v0.15 diagnosis of mechanical leg contact. It uses actual sustained original third-strip non-foot contact, not a simulated artificial jam or push. Each matched release arm operates for 2.4s on a captured genuine native onset, with no pose assignment within the live arm. Separate continuous live implementation provided for later exploratory integration.

**Training:** 24 normal-start attempts, 13 first-gap passes, seven distinct snag seeds, 16 actual native snapshots. Five branches per snapshot =80 native trajectories, 95,014 physics substeps. 450 AdamW updates on 45→32→5 classifier. Contact-aware retract/lift→reach→recontact adds bounded one-leg Cartesian DLS residual to frozen gait with support guards.

**Independent results:** validation 0/3→1/3 local success, learned and heuristic tie; test 2/10→3/10 common valid, or 2/14→3/14 all attempted. Rear strip clear stays 1/10, mean forward progress .113→.136m, mean sampled snag force21.07→20.07N. Added one fall; no strict promotion. All raw attempted outcomes, numerical eligibility, model and action labels retained. This is local release+progress success, not second-gap completion.

[Detailed native evidence and API](terrain_snag_release_v17.md) · [model card](MODEL_CARD_TERRAIN_SNAG_RELEASE_V17.md) · [exact native matched validation replay](../evidence/terrain_snag_release_demo_v17.mp4) seed170948, frozen −.123m and learned +.621m rear clear, selected validation sample not heldout performance.

The lack of reliable recontact identified in v16 and the newly observed fall here mean integrated policy remains diagnostic only. Main unchanged.
