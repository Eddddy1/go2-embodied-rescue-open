# v0.15 second-strip foot residual selector (experimental)

- File: `models/terrain_foot_branch_v15.npz`, SHA256 `42abed61424b1db299df3085d9c2bb2bae1a52b52ce0aab3a6fe54a2f7433f62`. Safe numeric load, no pickle.
- Architecture: normalized 90D input, 64 and 32 tanh hidden layers, five residual modes. Native 235D reference gait frozen; uses actual terrain rays/contact/proprioception, local DLS joint target mapping.
- Data: `datasets/foot_branch_v15/train.npz`, 222 native teacher observations, action labels and 5-mode score/quality arrays, only 15500–15515 seeds. No evaluation data or external raw policy weights.
- Training: 1,110 actual 200ms native branches (110,439 physical substeps) and 1,200 supervised AdamW updates. 168/222 zero-residual labels; sparse coverage of useful nonzero modes.
- Validation 1/8 vs baseline0/8, test0/12 vs baseline0/12; no separate closed-loop gain, no model promotion. Physical heuristic test2/12 is **not** the trained student's result and introduced two body exits.
- Intended use: reproduce diagnostic in original MuJoCo normal-start second-gap supported condition. Not hardware, generalized locomotion, rescue or safety certification.
- [Protocol and evidence](TERRAIN_FOOT_BRANCH_V15.md).
