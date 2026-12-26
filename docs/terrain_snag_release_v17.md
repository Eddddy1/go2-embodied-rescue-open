# v0.17 — measured native snag release (experimental; not promoted)

## Scope and actual data
This is a local conditional release skill on the **original** third raised terrain strip, not a learned complete route, not the v16 all-feet-loaded step, and not previous externally pushed recovery. Each seed starts from an ordinary simulator reset, then the frozen v14 first-gap prefix and envelope command proceed physically until first genuine strip snag. No geometry modification, synthetic initial leg snag, body wrench or fabricated labels. The detector is explicitly instrumented using actual third-strip geom contact: same single leg's non-foot collision normal force >5N for 3 consecutive 20ms samples, |world vx|<0.18 m/s and upright >0.75. It does not use a camera-only perception pipeline; contact association is privileged native simulation instrumentation. Matching uses actual full `mjSTATE_INTEGRATION` and frozen reference-action buffers saved from this history. Each subsequent 120-control matched trial begins at that captured state as its own initial condition; no state overwrite or injected forces within a live arm. The integrated v18 diagnostic can use the detector on a continuing live state without any capture/restore. Ideal map/pose is inherited from v14.

Training seeds 170700–170723 (24 attempts, 13 first-gap passes, 7 distinct snag seeds) contribute at most 3 real timepoints per seed spaced >=25 control intervals. 16 genuine snapshots, all common numeric-valid; observations are not 16 independent layouts. All attempted seeds retained. Five native branches per snapshot, 80 trajectories, 95,014 actual 2ms physics substeps (some stopped early for real risk). Random-init 45→32→5 classifier trained for 450 AdamW updates; actual label counts [5 frozen,6 lift-retract,1 deep-retract,1 backoff/reach,3 inward/reach]. Features: measured per-foot load, slip, nonfoot force, clearance, preview rise, velocities / position; native strip-contact force per leg, body XY velocity, upright, heading, and selected snag-leg mask. No seed/future branch outcomes as inputs.

The selected action modifies one snagged leg only, sequences retract/lift, reach and recontact over 30 controls, with loaded-leg attenuation and two-other-foot support condition; if support is absent, defers. A bounded DLS Jacobian residual is added to the frozen rough gait, clamped to ±[0.15,0.32,0.35] rad per leg, native joint range and torque-speed clamps. Mode 0 stays frozen. Different bounded Cartesian paths and a short backward gait command are compared in training. Contact detection, coordination and residual magnitude remain physically imperfect. The actor cannot guarantee snag release.

Each 2ms native substep checks tall obstacle contact (>1N), complete body envelope crossing ±0.8m, total normal contact force >10,000N / warning / nonfinite state; fall is upright<0.55 or body height<0.19m at control sample. Force cutoff is numerical sanity, not true hardware safety. Per-leg snag forces and approximate impulse are measured at 20ms, not exact continuous contact impulse. Local success: no risk stop, final >=10 consecutive samples below 5N and final forward progress >=0.12m after 2.4s. TIMEOUT in receipt means reaching fixed horizon; local success is separate. Rear envelope clear of actual strip xmax is separately measured. This local success is **not second-gap or rescue completion**.

## Train-only oracle (not student)
Teacher chooses valid, no-risk, local success, larger native progress, lower measured snag force in order. Frozen 6/16 local successes, 2 risks, mean progress 0.202m, mean sampled snag31.93N, strip rear clear1/16. Hindsight train oracle 7/16, zero risks, .229m,24.64N, rear clear2/16. The fixed heuristic lift/retract achieves 5/16,1 risk; lower sampled force alone does not imply progress. The 16 labels are sparse and correlated within seven seeds.

## Independent matched validation/test
10 freshly seeded validation attempts (170940–170949): first-prefix passes 5, 3 true snag onsets, all common numeric-valid. Frozen 0/3 local success (0/10 all attempts); heuristic and learned 1/3 (1/10 all attempts). Learned chose same heuristic mode on every onset. No risk during matched local branches. Mean progress −0.009→0.236m and snag force8.92→7.40N; rear-clear0→1. Validation strict gate fails because learned ties heuristic.

14 independently seeded test attempts (170960–170973): 12 first-prefix passes, 10 genuine onsets, all common numeric-valid.

| Test metric | Frozen | Heuristic | Learned |
|---|---:|---:|---:|
| Local success / common onset | 2/10 | 2/10 | 3/10 |
| Local success / all attempted | 2/14 | 2/14 | 3/14 |
| Branch risk stops | 0 | 1 | 1 |
| Release observed once | 9 | 7 | 7 |
| Forward progress threshold | 2 | 2 | 3 |
| Rear strip clear | 1 | 1 | 1 |
| Mean progress (m) | .113 | .121 | .136 |
| Mean sampled snag normal force (N) | 21.07 | 18.99 | 20.07 |

The learned arm adds one fall on seed 170960 (same fall in heuristic, frozen did not fall). Seed170962 previously succeeds frozen but regresses with heuristic/learned. Seed170964 and 170972 gain local success; 170968 retains success. The learned arm had three successful local branches, but release event frequency dropped compared with frozen. All branches satisfy numerical sanity (max observed total normal force validation 739.87N, test 1,730.22N; not physical load claims). First-prefix failures validation: 3 body exits, 1 obstacle contact, 1 entry miss; test: 1 body exit,1 contact. Further before-onset failures and no-onset seeds stay in the raw attempted denominator; no cherry-picking a subset as route success.

Gate requires strict local success improvement versus both frozen and heuristic, no risk increase and no per-terrain regressions. Validation and test both fail. **No promotion.** Test local gain at the cost of fall is insufficient; actual full continuous performance requires separate v18 fresh evaluation. Results also do not establish sim-to-real hardware safety.

## Reproduce and API
With pinned native and rough reference assets:
```bash
python -m training_public.terrain_snag_release_v17 --mode train --output /tmp/snag_v17
python -m training_public.terrain_snag_release_v17 --mode test --output /tmp/snag_v17
python -m unittest discover -s tests -p test_terrain_snag_release_v17.py -v
```
Numeric-only model `models/terrain_snag_release_v17.npz`, actual generated labels `evidence/terrain_snag_release_labels_v17.npz`, compressed split receipts with complete integration vectors/buffers and branch traces `evidence/terrain_snag_release_{training,validation,test}_v17.json.gz`. The capture count, not the descriptive capture-search termination label, establishes snag onset; a row with captured states can have search status NO_SNAG because the search ended after saving snapshots. Data are simulator-generated and original external tensors are not redistributed.

For continuous exploratory integration: `SnagProbe` subclasses v15 branch FootProbe; after ordinary reset, call `reset_snag()`, then assign `e.skill=SnagSkill(actor=load(path))`. Existing high-level envelope command sets e.cmd each 20ms; its `advance()` invokes detector/skill and native risk checks. Or compose `skill.maybe_start(e)` and `cmd,delta=skill.control(e,cmd)` (does not advance/reset physics). The skill is one-shot, and a fixed mode can be assigned for diagnostic heuristic. This is explicitly not a default controller.
