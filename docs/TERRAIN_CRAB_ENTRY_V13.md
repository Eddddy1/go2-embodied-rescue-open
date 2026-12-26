# v0.13 normal-origin first gap via sideways approach

Original v09 physical tall boxes and fixed/irregular terrain, no push, no normal-origin pose override. This approach keeps heading near forward while shifting laterally in the spacious approach, then verifies arrival at negative gap entrance before using the same fixed .42m/s guidance through the first gap, followed by zero-command gait braking. All physics continuous; strict robot collision-geom sampled AABB world-Y ±.8m and physical tall obstacle force >1N checked every native 2ms. Known map coordinates and ideal pose, not real sensor or full route.

A learned candidate uses the frozen v11 actual motion response model for bounded short-horizon lateral approach; compare two fixed trust penalties on 6 development seeds. Chosen conservative candidate dev5/6 vs analytic3/6. Independent validation and test:

| Arm | Val first-gap success | Test first-gap success | Test contacts | Test falls | Test body boundary exits |
|---|---:|---:|---:|---:|---:|
| Analytic crab | 5/6 | 4/8 | 0 | 0 | 2 |
| Learned conservative crab | 2/6 | 4/8 | 0 | 0 | 4 |

Both validation and test candidate gates fail; learned candidate not promoted. All analytic test successes are fixed terrain (4/4); irregular 0/4. This is a new normal-origin first-obstacle achievement in some conditions, not whole course or risk qualification. Mean analytic final X1.782m. Actual selected success replay, test seed14244, 4,100 native physics substeps, 0N obstacle contact, body edge .695m, final 1.897m. [Lossless report index](../evidence/terrain_crab_entry_v13/index.json).

## Independent matched v12 strict-prefix comparator

After the analytic crab diagnostic, freeze that simple controller for a separate post-diagnostic hypothesis, with completely fresh 14300–14305 and 14320–14327 seeds. Compare with unchanged v12 prefix under the same strict first-obstacle terminal conditions, original geometry and normal reset. Both val/test risk gates fail due new exits/contact; no promotion.

| Fresh paired cohort | v12 strict prefix | Analytic crab | Crab contacts | Crab falls | Crab body exits |
|---|---:|---:|---:|---:|---:|
| Validation 6 | 0 | 3 | 0 | 0 | 3 |
| Test 8 | 0 | 4 | 1 | 0 | 2 |

Fresh test successes: three fixed and one irregular. Mean final world X .452→1.670m. This confirms a genuine first-obstacle progress improvement from normal origin, but does not qualify safe robust navigation. [Raw paired report](../evidence/terrain_crab_comparison_v13.json.gz).

[Actual selected independent fixed-terrain crab replay](../assets/terrain_crab_v13_demo.mp4), seed14244 starts at (0.0183,−.0148), ends (1.8969,−.4793)m, 4,100 native physical substeps (8.2s), 0N obstacle contact, peak body edge .6949m. Exact receipt equality. 9.2s silent clip with final hold. This is **a selected successful first-gap test**, not the whole route nor the independent matched v12 comparator cohort.
