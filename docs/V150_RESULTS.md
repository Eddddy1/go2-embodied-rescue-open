# v148–150 — 9 cm entry stance clearance and the new exit constraint

## Scope

The original 9 cm second-strip shape (.22 m half-width, 1.2 m half-y,
.09 m height) remains translated to center x=1 m as an isolated
fixture. This is not the original complete course. Keep exact physical
collider and friction, same 6.72 s budget, actual +.30 m/s command
.6–6.0 s, physical terminal stage260, exit reference x1.332, 2 ms
integration / 24 ms MPC / 3 SQP / 100 QP, original 23.5 Nm / 30 rad/s,
all original physical, terminal, solver, corrected contact classifier
and actual-support release criteria. No hardware, training or default
promotion.

## v148 actual entry stance mechanism

Read-only prior v147 eight native traces (not additional integrations):
RL ground target .748 m, actual near-entry max x .774035 m; max
observed forward deviation 26.035 mm. RL side-loaded samples
108 (oracle-region) and 242 (sweep-resolved) during their near-side
stance, stopped on actual near-edge calf contact in all eight.

Eight fresh frozen sweep-resolved normal-origin diagnostics, four
domains × two poses, **8/8 original nonfoot stops**, all numerically
valid, 15,949 actual steps and 318,980 geometry queries. Native each
step actual ground/top/side force, foot centers, plan, root and torque
requests/applied/velocity; actual SSQP frame FK at the *same stage
endpoint* as the solver prediction (both expressed in the same SSQP
model frame rather than subtracting a sphere center from a frame).
RL near-ground stance 481 side-loaded foot samples, maximum actual x
.773038 m, forward deviation 25.038 mm, nonfoot min .184 mm,
all stops RL calf near edge. Ground-loaded actual forward motion
sometimes >1 m/s within the short impulse/liftoff interval.
48 aligned RL frame pairs: actual frame x exceeds predicted next
frame by 29.315–47.430 mm, actual frame minus physical sphere center
12.818–15.371 mm. Real RL requested/applied max 15.861 Nm,
zero RL near-stance torque clipping; no evidence that software torque
saturation caused this particular discrepancy. Large dynamic error
is measured, not a causal proof of one subsystem.

Candidate target is evidence-based. Near edge x=.78 m, foot radius
.022 m and separate 5 mm reserve => actual sphere center should be
≤.753 m. Subtract prior worst observed forward deviation 26.035 mm
=> commanded nominal proxy ≤.726965 m. The closest already tested
statically feasible near-side target at or below that bound is .708 m
(v147 static grid .748/.728/.708/.688). This is a diagnostic
target, not a claim of guaranteed actual clearance because planner
frame and sphere center differ.

## v149 design: target versus hard model stance-region bound

8 fresh matched groups ×3 =24 real native attempts, 49,470 steps,
989,400 real geometry queries, all numerically valid.
- **base** frozen 9 cm sweep-resolved.
- **target** project near-side ground target x to .708 only,
  original planned contact-frame region upper bound .748.
- **region** same target plus tighter planned near-side stance frame
  upper bound .708 before model finalization constraint updates.
  All other foot targets, physical collision geometry, actuator
  limits, time, corrected guard and solver settings unchanged.
Both candidate arms eliminated the actual RL near-side side-loaded
foot samples and the original calf nonfoot stops in 8/8. Base 8/8
nonfoot stops. Both candidates 8/8 fail-closed at FL first trailing
edge release stage175 (step2100), not physical successes; actual
incoming pair loads were confirmed but nonfoot margin too small.

| Design metric | Base | Target | Region |
|---|---:|---:|---:|
| Original strict local success | 0/8 | 0/8 | 0/8 |
| Nonfoot-contact stops | 8 | 0 | 0 |
| Fail-closed transfer stops | 0 | 8 | 8 |
| RL near-stance side-loaded samples | 402 | 0 | 0 |
| RL near-stance min nonfoot clearance (mm) | .230 | 8.040 | 14.796 |
| RL near-stance max actual x (m) | .772992 | .751746 | .744139 |
| RL actual forward deviation from own target max (mm) | 24.992 | 43.746 | 36.139 |
| Max actual nonfoot force (N) | 48.789 | 0 | 0 |
| Median final sampled root x (m) (different stop scope) | .970145 | 1.035819 | 1.036134 |
| Other RR side-loaded samples | 11 | 18 | 16 |

The tightened planned region is not a hard actual-foot position
guarantee: true frame tracking error worsens, but actual absolute
stance clearance improves. Select region for fresh paired confirmation
of this partial entry mechanism, **not end-to-end qualification**.

## v150 fresh independent region verification

8 new matched pairs, 16 actual attempts, 32,669 native steps,
653,380 real geometry queries, all numeric valid.

| Test metric | Frozen base | Entry region |
|---|---:|---:|
| Original strict local success | 0/8 | 0/8 |
| Actual nonfoot-contact stops | 8 | 0 |
| Fail-closed transfer stops | 0 | 8 |
| RL near-side stance side-load samples | 401 | 0 |
| RL near-side min nonfoot reserve (mm) | .166 | 14.826 |
| Max actual RL center x (m) | .773059 | .744082 |
| RL near ground max forward deviation (mm) | 25.059 | 36.082 |
| Max actual nonfoot force (N) | 48.887 | 0 |
| Median sampled stopping root x (m) | .970161 | 1.036110 |
| Other RR side-loaded samples | 11 | 16 |

All region runs reach the first FL exit gate at 2100 with real pair
load confirmation. FL whole-nonfoot min during sampled exit has range
.017–1.458 mm across runs, so the unchanged 5 mm margin gate correctly
rejects all. FL exact edge foot minimum remained ≥9.034 mm, not the
main limit. RL calf collision mechanism removed on the tested local
entry; another physical proximity limit explicitly exposed. Residual RR
side-loaded foot samples remain, so **cannot claim no new risks or
whole-course success**. No 13 cm progression. All starts remain normal
and physics untouched.

## v150 additional static exit diagnostics

From actual region 16 (design+test) failed FL gate states, choose exact
native sample of minimum FL nonfoot margin; the stored 24 pre-stop
integration states include the same step, hash verified and same
actual sphere center. First minima near step2084–2087; all source
states real, not synthesized. Solve actual FL DLS IK preserving
observed root, y and two z assumptions (.022 ideal sphere tangent and
actual compressed z). 160 static endpoint probes, 580 native clone
forwards, 1600 distance queries, zero integration.
At **actual sphere x1.352** both assumptions qualified 16/16,
min nonfoot ≥29.548 mm. At sphere x1.332, ideal floor only3/16,
observed z15/16; at1.312/1.322 several fail. Sphere x1.372 also
16/16. Desired-vs-real sphere lag at the minimum up to .025375 m.
Naive shifting desired sphere to x1.392 (minimum actual safe endpoint
1.352 + observed lag, rounded to next tested 2cm interval) is not a
valid universal solution: independent static endpoint checks at
earliest actual ring state and true minimum state, same root,
sphere 1.392 only16/32 and12/32 respectively vs 1.352 32/32 both.
128 further static checks, 2502 forwards/1280 queries.

Additionally hold the other three actual world foot centers fixed,
hypothetically change whole root x by 0/+.02/+.04 and solve each leg's
IK, using true geometry and joint limits. 144 hypothetical body
configurations × four leg IK=576 checks, 2328 forwards,5760 queries.
For sphere center x1.352 at original root, 16/16 all four geometric
IK endpoints qualify; +.02 gives3/16, +.04 0/16. For sphere x1.372,
16/16 at original and+.02,3/16 at+.04. Sphere x1.392 only8/16
original and+.02,0/16 at+.04. **Moving root forward blindly can harm
another supporting leg.** No actual force or balance proof or dynamics.

Crucial frame correction: actual model FK at the static 1.352 sphere
solution maps to SSQP foot frame x1.371085–1.371456 (frame-center
offset 19.119–19.466 mm); sphere 1.372 maps to frame
1.391212–1.391583 (19.212–19.586 mm), not sphere target1.392.
For nominal sphere tangent, SSQP frame z≈8.73–8.97 mm.
64 actual static SSQP FK evaluations, no physical integration.
Independent actual stage173/174 aligned FL frame errors are
−20.411 to −8.359 mm (actual-predicted), with actual frame minus
sphere x16.695–18.138 mm. This distinguishes actual tracking
shortfall from coordinate offset, rather than treating the whole
sphere-versus-planner-target difference as pure controller error.
Next candidate should parameterize a **frame target** mapped from
verified sphere geometry (+real aligned frame tracking error to
inform reserve) and model contact frame height representation while
preserving the real floor. A frame target near1.392 is geometrically
different from infeasible sphere x1.392. Actual planned contact
does not imply physical touch. Verify strict native gate; no
unvalidated safety claims.

**Total v148–150: 48 actual translated 9cm local normal-origin attempts,
98,088 native 2 ms steps, 48 numerical-valid; 0 strict, 24 actual
nonfoot stops and 24 fail-closed transfer stops; 1,961,760 actual
all-leg geometry queries (not extra dynamics), zero training gradients
or full-course. Static 288 FL probes +576 whole-body leg IK checks,
5410 forwards/8640 distance queries and 64 SSQP FK calls separately.
Existing 5cm qualification unchanged.**
