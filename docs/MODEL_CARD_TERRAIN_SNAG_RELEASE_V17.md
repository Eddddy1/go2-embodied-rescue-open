# v0.17 local snag release experimental classifier

- Artifact: `models/terrain_snag_release_v17.npz`; SHA256 `0d1311f866b9380f45cb4eee4f91879c814ad0959ab8da8203ad2cb871d995c6`. Numeric-only checked loader, no pickle.
- 45→32→5 classifier; selects one bounded local snag-release profile, including frozen/do-nothing. Uses native strip-contact association, leg load/slip/clearance/terrain preview and body state. No future, seed, or domain ID input.
- Train: 24 normal-start attempts, 13 first-gap passes, 7 distinct snag seeds, 16 actual native state snapshots. 80 native alternatives/95,014 physics substeps, 450 AdamW updates. Labels correlated across 7 seeds; no heldout reuse.
- Validation local success 0/3→1/3, ties fixed heuristic. Test 2/10→3/10 common eligible (2/14→3/14 all attempted), one added fall. Strict gate fails. Not a qualified skill, no default promotion.
- Intended only for simulator research under measured original third-strip contact onset and unchanged reference gait; no hardware safety or full-route claim. See [full experiment](terrain_snag_release_v17.md).
