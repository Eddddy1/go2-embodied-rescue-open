# v133–135 — bounded support overlap and measured contact transfer

## Scope and invariant benchmark

Civilian Go2 rubble-rescue research, one **original** 5 cm strip only (center
1.0 m, half-width 0.23 m, far edge 1.23 m). Same original MuJoCo plant, friction,
initial pose and geometry within matched groups, v132 exit target x=1.342 m,
6.72 s physical budget, +0.30 m/s command between 0.6 and 6.0 s, terminal
stage 260, original torque/rate caps 23.5 Nm / 30 rad/s, 2 ms dynamics,
24 ms MPC, horizon 20, three SQP/100 QP. Same existing strict physical,
terminal rear envelope >1.25 m, settling and solver criteria. No whole course,
hardware, training gradients, or default-controller promotion.

The v132 failure mode was FL descent around stage 170: no actual FL ground
load at nominal contact switch, and actual lower-leg clearance below 5 mm
despite completing the strip. This batch changes planned contact timing, not
terrain or physical duration.

## v133: separate the outgoing support pair from incoming touchdown

- **fixed**: v132 ungated exit target and original contact switch (stage 170).
- **overlap**: retain the FR/RL outgoing support pair for three stages
  (72 ms; physical stages 170–172); incoming FL/RR follow their landing
  targets with contact constraints disabled, then switch at stage 173.
  Compress the next swing into the remaining seven stages, with no change
  to the physical clock or terminal time.
- **confirmed**: same planned overlap but only release when both incoming
  feet have >1 N load on the planned surfaces for at least three consecutive
  native samples and the FL nonfoot margin at the planning boundary is
  >=5 mm. Stop the simulation if not admitted by stage 173. This is not a
  physically demonstrated recovery controller.

Design: 8 independently seeded matched groups (four domains x two poses),
24 attempts, 70,368 native steps, all numerically valid. Old and timing-only
overlap each 8/8 strict physical success, but sampled FL strip clearance
(foot + all collidable nonfoot leg geometries) >=5 mm in 0/8 vs 8/8.
The confirmed variant rejected all 8: the actual FL ground contact was not
present at stage 173. No physical collision or fall in any attempt.

## v134: distinguish intended touchdown from measured contact

Added a **bridge** arm: forecast incoming stance at the original boundary
while keeping the outgoing pair in planned stance through stage 172. This
permits the optimizer to anticipate incoming support but does not prove it
already exists. The guarded **bridge_confirmed** also checks the FL foot and
nonfoot margin at release and the physically measured incoming load streak.
The design swing-only guard is retained as a recorded negative result, not
redefined.

8 fresh matched groups, 32 native attempts, 102,384 native steps, all
numerically valid. Fixed and overlap both 8/8 strict, but 0/8 vs 8/8
strict+sampled clearance. Ungated bridge completed 8/8 and both incoming
contacts measured at release, but only 3/8 cleared the full sampled margin.
Bridge-confirmed completed 4/8 (three joint physical + full-window clearance
+ measured support successes), with four fail-closed rejections. An
instantaneous clearance gate is insufficient for the entire motion.

## v135: independent locked comparison

16 fresh matched groups (8 domain seeds x 2 initial poses) with 48 separate
normal-origin native attempts; 151,008 dynamics steps, all numerically valid.
Study selection recorded before this run in `protocol.json`. Retained
fixed, timing-only overlap, bridge-confirmed as diagnostic. No qualification
threshold changes.

| Held-out physical metric | Fixed | Overlap | Bridge-confirmed |
|---|---:|---:|---:|
| Strict original local success | 16/16 | 16/16 | 8/16 |
| Strict physical + sampled FL >=5 mm | 0/16 | 16/16 | 6/16 |
| Strict + sampled margin + actual incoming support at release | 0/16 | 0/16 | 6/16 |
| Fail-closed support transfer rejection | 0 | 0 | 8 |
| FL nonfoot min range across runs, mm | 0.747–2.219 | 9.522–12.189 | 1.714–5.643 |
| FL foot min range, mm | 4.448–10.235 | 9.439–10.030 | 11.238–11.946 |
| Median whole sampled FL margin, mm | 1.319 | 9.672 | 3.654 |
| Outgoing pair both actually loaded during stages 170–172 | 280/576 | 576/576 | 576/576 |
| Solver nonconvergence flags / actual solves | 98/4480 | 111/4480 | 98/3624 |
| Minimum final rear envelope in completed runs, m | 1.273513 | 1.273566 | 1.274555 |
| Median final peak speed, m/s (completed only) | 0.02796 | 0.02825 | 0.02075 |
| Max nonfoot force, N | 0 | 0 | 0 |

The timing-only arm retained all original successful groups and improved
the median sampled whole-FL strip margin by about 7.33x with zero contact
guard events. It is not a contact-qualified controller: both incoming feet
achieve the three consecutive measured load samples only at step
2087–2089, 11–13 native steps (22–26 ms) **after** the fixed release
at step 2076. The original switch at 2040 was 20–22 steps (40–44 ms)
before its actual confirmation. The bridge-confirmed arm therefore
does not justify progression to higher strips despite measured support
in eight successful runs. Two completed low-friction legs dip below 5 mm
over the actual clearance window despite passing the boundary gate.
All eight rejected high-mass/combined attempts had both incoming loads
but insufficient FL geometric clearance when evaluated at stage 173.

## Measurement limits and next mechanism

Geometry sampled every 2 ms for FL over stages 166–176; five collidable
geometry-to-strip queries per position, preserving native signed distance
and conservative positive AABB separation where applicable. 12,768 actual
trace positions and 63,840 distance queries (no extra integration steps).
Contact force receipts are from each MuJoCo dynamics step, with post-step
kinematics for distance; no substep continuous collision proof or
whole-body all-time geometric guarantee. The 5 mm threshold is additional
local diagnostic reserve; not a hardware safety certification. The
swing-only confirmed arm only gated nonfoot margin, and bridge-confirmed
gated both foot/nonfoot at the planning boundary. Every arm's post hoc
qualification uses both and actual full sampled window. Archived
`summary.json` recomputes counts from raw compressed records.

Mechanism to test next: **decouple incoming planned touchdown from outgoing
departure**. Preserve swing-only overlap (clearance advantage), announce
incoming stance at 173, keep FR/RL stance for one or two further bounded
planning ticks while checking both incoming actual surfaces/load streak
and available whole-FL clearance. This addresses the observed 22–26 ms
contact delay without extending physical budget; a five-stage overlap
compresses the next swing and may introduce losses, so independent
native qualification is required. Test a bounded planned bridge at
173 versus the early bridge at 170 and fixed overlap; no assumption that
simultaneous actual contact equals caged or robust clearance. Stop if a
safe, physically successful transfer cannot be validated. No higher strip
or default promotion on current evidence.

Total v133–135: **104 real native attempts, 323,760 native 2ms dynamics
steps, all numerical-valid, zero training gradients**, 20 fail-closed
simulation terminations, no physical nonfoot/fall/solver-exception events.
