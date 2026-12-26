# v20 direct-distillation actor model card

- Selected post-PPO weights `models/terrain_direct_distill_v20.npz`,
  SHA256 `dde3f74bc73b5029f26789a583d7c6d11aac0babe544e2d40d038b89b122f813`,
  256→128→128→12 tanh direct joint-target actor. Numeric NPZ, no external
  policy weights embedded. Separate BC checkpoint retained.
- Actual native BC labels: 2803 from 20 flat teacher rollouts, 1800 supervised
  updates; numeric label shards and exact hash verified. Actual PPO
  9216 transitions, 127 completed training episodes.
- Learned inference has no frozen ONNX actor output. Ideal simulator
  proprio/rays, contact, pose and phase; fixed forward/lane objective.
- Validation and test learned zero completion across all domains. Both
  BC and PPO flat test 12/12 falls, though PPO progress .196→.487m
  and measured forward contact pairs52→87. Dev advancement gate failed,
  no training on harder domain. Aggregate native heldout numeric audit
  passes (no numeric/warning events) but physical safety/performance gates
  fail. No promotion.
- Intended only as experimental native simulation diagnostic, not reliable
  gait, hardware deployment, full route, or certified safety.
