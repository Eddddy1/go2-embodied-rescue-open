# Generated public training data

- [nav_dagger_v01.npz](nav_dagger_v01.npz): 1,810 actual simulated mixed-rollout samples, arrays features (1810,75), labels (1810,), episode (1810,). Load with numpy.load(..., allow_pickle=False). [Collection protocol](../docs/NAV_DAGGER_V01_MODEL_CARD.md).
- [Analytical navigation generator](../training_public/nav_v01.py): 46,080 training timesteps across 80 layout seeds, regenerate with the training command in the navigation card.
- [Native teacher collection](../training_public/collect.py): 1,670 RGB/sensor frames in 11 episodes, regenerate using the native GRU card.
- [Support data generator](../training_public/support_v01.py): 2,592 static captures grouped by scene; [candidate](../training_public/support_v01_candidate.py) adds a fresh 576-frame test split. See model cards and receipts for class distributions. RGB files are regenerated, not bundled.
- Terrain rollouts are generated at runtime as recorded in the model cards.
All newly generated files and source are Apache-2.0; external assets fetched separately retain their respective licenses.
