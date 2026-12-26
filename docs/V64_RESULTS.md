# v64: navigation under concave and occluded topology

The earlier v0.3 direct GRU passed 40/40 within rotated single and multiple
compact box distributions. The new flat-ground course is deliberately
different: compact retention control, rear-opening U trap, staggered
wide barriers, L corner with downstream obstacle. Eight development,
eight validation and sixteen locked test layouts, fresh seeds and
matched launch/noise within each four-arm comparison. Offline
clearance-inflated geometric route exists for every start, but this
does not establish physical traversability. Oracle grid **never enters
runtime inputs**.

Same frozen 45D low-level PPO, 72 horizontal native range measurements,
integrated simulated body velocity/gyro odometry, 25 mm range noise /
2.5% dropout, 38 s budget and unchanged .35 m goal, fall, contact and
bounds conditions. Compare frozen v03 DAgger GRU, original reactive
heuristic, scan-only occupancy and accumulated occupancy. The two grid
policies have the same planner and controller, only retained evidence
differs. A* works on observed cells and penalized unknown cells; no
oracle obstacle inputs. This is not certified free-space planning:
unknown cells may be traversed, map resolution approximates
geometry, range dropout is ambiguous, odometry is idealized.
No learned gradient updates.

The optional navigation override receives only copies of existing
measurements, odometry, goal, and proposed command; default behavior
unchanged. Explicit native substep counts and numeric warnings recorded.

Inspiration: Elfes, [Using occupancy grids for mobile robot perception
and navigation](https://ieeexplore.ieee.org/document/30720/);
Yamauchi, [A Frontier-Based Approach for Autonomous Exploration](https://www.cs.cmu.edu/~motionplanning/papers/sbp_papers/integrated1/yamauchi_frontiers.pdf).
We retain partial occupancy evidence and use a goal-directed unknown-cost
grid search, **not** a reproduction of full Bayesian mapping or frontier
exploration.
