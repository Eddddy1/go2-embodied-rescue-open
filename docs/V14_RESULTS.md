# v0.14 — Continuous supported two-gap passage; lateral tracking and disturbance onset

Independent experimental branch building on v0.13. No default controller or main-branch change. All results are simulation, not real robot or complete rescue performance.

## Main result: two original boxes passed without resetting

The second-gap initialization confound is removed by using the actual stable first-gap handoff. For every matched arm, the first-stage trajectory is identical from the normal start. The newly selected measured envelope feedback controller achieved **3/12** two-gap passes on fresh test versus **0/12** with the baseline continuation. Nine trials reached the handoff in both arms; conditional 0/9→3/9. The three passing trials include one fixed and two irregular scenes; all have zero obstacle contact and measured whole-body envelope ≤0.8m. Body exits fell from 8 to 3, contacts rose from 1 to 2; no falls in either test arm. Dev 0/8→2/8 but new exit, val 1/8→2/8 with no new safety violation; the dev and test strict gates fail. No promotion. Across 72 actual attempts 426,877 physics substeps (108,151 after the genuine handoff). The 9 test handoffs have 2–4 loaded foot geom contacts. The exact native irregular test seed 14505 replay is 15.3s, initial x −.022m to final 3.273m, 7,150 substeps, 0N box contact, peak body edge .754m. [Actual native video](../assets/terrain_supported_continuation_v14_demo.mp4) and [replay receipt](../assets/terrain_supported_continuation_v14_demo.json).

[Detailed protocol, failure analysis and reproduction](TERRAIN_SUPPORTED_CONTINUATION_V14.md).

## Entrance tracking: better capture, not better traversal

58 native matched first-gap episodes. Candidate uses frozen learned v11 response plus measured lateral dynamics and body bounds; no new training. Own entrance acceptance val1→8/8 and test1→10/12, but the candidate permits a moving handoff. Same geometry-only criterion val1→8/8 and test2→11/12; same speed-constrained criterion val1→3/8 and test1→3/12. Strict pass val1→0/8, test1→1/12; test contacts0→3 and body exits1→7, each arm one fall. Irregular 0/6 in both test arms. The candidate does not improve first-gap reliability, so do not substitute it into the two-gap result.

[Detailed protocol and diagnostic](TERRAIN_LATERAL_ENTRY_V14.md) · [selected exact fixed test replay](../evidence/terrain_lateral_entry_demo_v14.mp4).

## Full-duration perturbation: early detection alone fails

New independent pre-push-origin protocol completes exactly the same 180–280N, 45–75Nm, 9–13 control disturbance even after measured fall, unlike earlier trigger-truncated trials. 24 train attempts × six branch controllers =144 native outcomes, 345,600 substeps; 20 common-numerically-valid labels, 450 gradient updates, selected numeric classifier. On fresh val16/test24 attempts all arms fall/cap breach. Common numerically valid test 23/24, strict/terminal 0/23 for all; delay vs learned mean peak3.448→3.565m, negative 3.321→3.282m but positive 3.565→3.825m. Validation common mean2.826→2.857m (all-attempt raw mean looks better but is confounded by unstable numeric cases). Detection ~36.7ms vs fall121.7ms; 12/24 attempts selected early intervention, no prevention. Actual v13 contact anomaly exactly replayed at 124ms, foot normal 651,207N, total 654,712N, all warning counters zero. All attempts retained and new predeclared 10,000N total-normal/warnings/nonfinite threshold reported separately. This is not a hardware load limit or evidence of real safety. No promotion.

[Detailed onset protocol, training artifacts and all-attempt vs common-eligible results](terrain_disturbance_onset_v14.md).

## Next research priorities

1. The continuous two-gap passage is now feasible, but new contact/exit and the fixed raised strip stall at x2.06–2.10 require better stance/foot placement and trajectory-specific correction. Train actual short-horizon foot placement rather than only increasing command speed. Freeze new candidate on development and use fresh independent seeds.
2. Stabilize the first-gap corridor after capture, with measured lateral and yaw tracking, not capture count as a surrogate for success.
3. Full-duration perturbation needs continuous balance or appropriately bounded severity curriculum; separate solver sensitivity from control research. Always report every attempt and common numeric eligibility.

Only project-owned generated numeric artifacts, simulation traces and code are added; pinned upstream weights are fetched and are not redistributed. Original private archive unchanged.
