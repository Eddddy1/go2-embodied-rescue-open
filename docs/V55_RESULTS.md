# v55: fresh native support perception with paired-ray uncertainty

The v0.3 dual model previously met its aggregate stress point estimate but
not the worst-scene/naive Wilson target, while sacrificing recall. Move the
night's next batch from repeated locomotion handoff experiments to sensing.

Create 60 fresh disjoint scenes:
20 train (2,000 frames), 16 calibration (1,600 frames), 24 test (2,400 frames),
100 static pose snapshots per scene, three corridor labels per frame. Total
**6,000 native virtual frames, 18,000 corridor labels, 9,204,000 measured
ray queries** (single and redundant dual/reference). These are static
MuJoCo observations, NOT integration steps or real-robot measurements.
Generate nominal, stress, and held-out extreme (2cm range noise,
25% dropout, ±16° roll/pitch, ±7cm height variation; scene occluder
probability .95). Extreme is unseen during training and calibration.

In addition to the frozen fused-depth 151 feature vector, retain 15 measured
per-view coverage/hazard/near-ground statistics, valid-union disagreement,
paired return height disagreement and ground reference count/spread.
No labels, scene ID, true robot height or world pose as learner inputs.
All raw native rays can be regenerated from script/config and per-scene
source receipts. Exact derived features and model inputs are published in
losslessly byte-sharded NPZs with SHA-256 validation on reading;
raw 51 MB working cache not distributed. This is not a hardware sensor
validation or ground-truth contactability guarantee.

Related work: selective classification/rejection and coverage-risk tradeoff
([Geifman & El-Yaniv](https://arxiv.org/abs/1705.08500)) and
[Conformal Risk Control](https://arxiv.org/abs/2208.02814) motivate
calibration on disjoint scenes and risk-specific acceptance. We use an
empirical scene constraint plus pooled Wilson checks, NOT a conformal
distribution-free guarantee; frames are correlated within scenes.
