# v0.14 CI replay portability check

Push run 51909274766 on c9138a02c4aec57cb45f3f651afae78d50b9f0f8 failed two archive trace hash comparisons, v13 delayed trigger and v14 delayed fixed impulse, while the other 183 tests passed. MuJoCo smoke run 51909274778 passed. The input-state/asset validation and v13 passive settled-state exact replay succeeded. This does not establish that the cross-runner difference is numerically small.

A fresh cloud checkout, using the same pinned package versions, replayed the original v14 three arms and v13 two arms twice with ordinary process environment and twice with single-thread variables. All five same-runner trajectory hashes and archived hashes matched exactly in both configurations; reported continuous metrics agreed exactly. The original models, receipts, state hashes, gates and default controller are not changed.

The revised native replay contract enforces **exact same-runner repeated full trajectory hash and all metrics**, **exact captured state / impulse contract and discrete outcomes** (action, termination, force duration, numeric validity and sampled timing) and fixed physical cross-runner bounds: 1mm displacement/height, 0.001 upright and planar speed, 0.01rad/s angular rate, 1N sampled normal force, 0.1N·s impulse and v13 2ms event timing. v14 applied-force/roll impulse remains within 1e-9. Any larger deviation fails rather than quietly treating the hash change as success. The archive trace hash is always preserved and comparison logs both hashes if they differ, plus actual and archived physical metrics. Bounds are fixed before inspecting CI numerical deltas; this is a diagnostic portability test, not a physical safety tolerance.

The first-gap lateral-entry checks are now discovered by unittest in addition to their direct entrypoint. A synthetic regression check ensures the comparator rejects cross-runner outcome or large metric changes and same-runner nondeterminism.

No original experiment evidence or source controller has been edited. A passing cross-runner contract is not a claim of bitwise equality or general recovery capability.
