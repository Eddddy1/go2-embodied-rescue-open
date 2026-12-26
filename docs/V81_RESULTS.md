# v79–81: frozen navigation policy sensor-domain stress benchmark

Following no locked success improvement from v75 bounded alignment
and v78 conservative speed upgrade, stop retuning the same layouts.
Here all three memory-based variants are frozen (v72 memory-cost,
v75 alignment, v78 alignment+speed), comparing the same heuristic
and v03 GRU with the same frozen locomotion interface. No model
training, controller tuning, or threshold selection after evaluation.
This batch assesses range-sensor corruption **only**; no synthetic
odometry drift, dynamics randomization, hardware or terrain transfer.

## v79: new scene cohort, nominal domain

24 independent new layouts, four per family:

- Original compact retention, U, narrow staggered, L families:
  16 layouts, seeds 81000–81015.
- Additional widened stagger group (81102/6/10/14):
  reduce each alternating barrier half-length 1.12 -> .92 m.
- Additional widened U group (81101/5/9/13): move side walls
  apart by .12 m on each side and extend connector to match.

The widened groups remain separately named and reported; never replace
original narrow cases. True-box geometry is used solely for offline
route feasibility at the fixed .55 m radius and evaluation. Every
attempt is retained, including geometric infeasibility. These
are static floor layouts and not victim-detection/rubble courses.
No known map or true pose is provided to inference.
The nominal domain remains the earlier 2.5 cm range noise and
2.5% dropout.

## v80–81: stress and extreme sensor domains

Use the exact same layouts, initial pose/yaw, layout+1200 random
seed, low-level policy and action limits, 38-second budget, .35 m
physical goal criterion, risk evaluator and existing hard guards.
Each native ray scan is corrupted by additive Gaussian noise
(standard deviation .025/.05/.08 m, clipped to sensor range) and
independent dropout probability .025/.10/.20, replacing dropped
returns with the existing range sentinel. Same RNG seed and sequence
among arms and domains until trajectories end; physical measured
ray returns depend on the different poses reached. No change to
physical dynamics or use of oracle information by controllers.
No separate injected odometry disturbance.

The motivation is the uncertainty in range-derived occupancy
(see [Elfes, 1989](https://ieeexplore.ieee.org/document/30720/))
and controlled sensor-failure evaluation
(see [A deep learning gated architecture for UGV navigation robust to sensor failures](https://www.sciencedirect.com/science/article/pii/S0921889018305645)).
These are design references, not reproduction of either method.
The three domains reuse the same layouts for paired comparisons;
they are **not** 72 independent layout draws. Assess each domain and
family separately and record paired goal/risk changes at layout level.
Numerically valid simulation or zero observed collisions is not a
general safety guarantee.

## Locked native results

Each cell is goal completions / observed risk outcomes, out of 24
layouts; risk = contact, out-of-bounds, or fall.

| Frozen arm | nominal | stress | extreme |
|---|---:|---:|---:|
| heuristic | 12 / 3 | 12 / 4 | 12 / 4 |
| v03 GRU | 13 / 11 | 12 / 12 | 10 / 14 |
| v72 memory-cost | 8 / 0 | 8 / 0 | 1 / 0 |
| v75 align | 8 / 0 | 8 / 0 | 1 / 0 |
| v78 align+speed | 9 / 0 | 8 / 0 | 3 / 0 |

All heuristic risk events are exits; all GRU risk events are contacts.
The memory arms are all timeout-heavy: extreme 23/23/21 timeouts,
respectively, not "robust" just because nobody observed a collision.

The nominal align+speed arm added independent U layout 81009
(37.42 s, travel 8.020 m, goal error .347 m) without losing any of
the eight reference successes. It loses that success at stress, and
at extreme loses six of its nominal successes; it retains
three. Relative to memory-cost in extreme, it adds compact
81012 and L 81011 without losing the reference's sole success.
All stress memory arms retain compact 4/4 and L 4/4, but no U,
narrow/wide stagger or wide U. Under extreme, memory-cost and align
only succeed compact 1/4; align+speed succeeds compact 2/4 and L
1/4. Relative to nominal the GRU loses 4 and gains 1 layout at
extreme (13 -> 10), with 14 contacts.

Offline .55 m grid feasibility = 16/24: all original narrow and
new widened stagger layouts are still infeasible at this conservative
discrete radius, while the wider U group has an offline path in all
four. The widened stagger variant improved heuristic outcome (4/4)
but did **not** open a .55 m circular grid route. This is geometric
evidence, not a proof that every continuous orientation-dependent
trajectory is impossible. Original and widened families are separately
counted; no attempts discarded. The four wide-U failures despite
offline feasible paths show geometry alone is insufficient.

Across all routes, the recorded no-path tick count of the
memory-cost tracker grows 2647 -> 2909 -> 4477 with sensor stress;
align 2762 -> 2944 -> 5322, align+speed 2774 -> 3175 -> 4857.
These are descriptive correlated ticks, partly affected by earlier
termination and actual motions. They support a concrete mapping
robustness diagnosis but cannot identify the cause without examining
actual occupancy evidence. Next distinguish near-maximum-range
noise-induced occupied cells, persistent false hits, inflated
clearance blockage, and odometry uncertainty using fresh layouts
and matched noise. Do not lower the hard margin or live guard to
recover apparent success. For an additional feasible stagger
control use a distinctly new family designed for the required radius
and report it separately.

**360 real native route trials** (120 per domain; same 24 layouts)
and 5,132,960 MuJoCo 2-ms calls (1,686,450 nominal / 1,670,060 stress /
1,776,450 extreme), all numerically valid, zero warnings. No learned
updates or default route promotion. No claim of true machine safety.
The align+speed arm is the leading *experimental* variant for this
matrix, but extreme 3/24 is not a credible general teacher.

Reproduce:
```bash
for domain in nominal stress extreme; do
  python -m training_public.nav_stress_v79 --cache .asset_cache --out /tmp/nav_stress --domain "$domain"
done
python -m training_public.nav_stress_audit_v81 /tmp/nav_stress
python -m unittest tests.test_nav_stress_v79 -v
```
The raw per-domain native routes, sampled tracker traces, actual
executed upgrade traces, paired layout outcomes and offline geometry
audit are under `evidence/nav_stress_v79`.
