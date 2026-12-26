# v65: development and native command tracking isolation

Development four arms, 8 matched cases each:
reactive 4/8 (2 bounds exits, 2 timeouts); frozen GRU 4/8
(4 contacts); scan-only and memory grids 0/8 (8 timeouts each).
The map models did find paths on many occasions. In memory-grid
case 64000, 95 planning calls and zero no-path events, yet traveled
only 0.258 m. Its last logged command was approximately .202 m/s
forward, and goal error 3.74 m. This distinguishes the control
interface issue from a pure search-feasibility failure.

Independent flat commanded-velocity probe: 3 translation/yaw launch
seeds, five constant forward commands, 5 s each, identical frozen
low-level PPO and zero lateral/yaw command, 15 native trials. The
initial .5s ramp is the same as the course protocol. No obstacles.
Measured displacement-based velocity from odometry after first second:

| Command (m/s) | Mean odometric speed (m/s), three runs |
|---|---:|
| .18 | .000298 |
| .22 | .000302 |
| .30 | .000301 |
| .40 | .209210 |
| .48 | .272094 |

Actual travel example seed64101: .014/.015/.017/.886/1.198 m.
All 15 trials consume their 5s diagnostic horizon (37,500 counted
native 2ms steps), numeric valid and no warning. This is **not**
a goal-reaching benchmark. These nearly identical seed repeats
vary launch translation and yaw only, not physical dynamics.
In this protocol .18–.30 m/s pure forward commands fail to produce
sustained locomotion. Short waypoints frequently request such
commands; this is direct evidence of a command/actuation
bottleneck, not proof it alone explains every timeout. Do not
globally raise speed without appropriate clearance and independent
physical risk assessment.
