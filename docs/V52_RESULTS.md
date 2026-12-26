# v52: post-step handoff transient audit

The v51 archive has five strict local step receipts: two development early
steps and three independent test results (two reactive, one early).
Inspect the actual first two seconds following measured strict dwell.
This is an archival audit, not new simulations or training.

| Seed/arm | Full route | Time from strict local step to second-stage stop (s) | Max body speed in first 2 s (m/s) |
|---|---|---:|---:|
|49062 early|Success|4.840|0.676|
|49080 early|Body exit|1.934|0.637|
|51203 reactive|Body exit|3.578|0.193|
|51223 reactive|Success|4.860|0.586|
|51203 early|Tall contact|1.712|0.647|

Velocity alone does not distinguish failures from successes. We cannot claim
that a high speed caused the contact: both success cases also reach high
speed. Earlier release can change the later trajectory, and the 51203 early
case has actual tall-obstacle force peak 203.77 N. The next experiment
isolates a bounded handoff command modification after the strict step,
without changing the trigger or resetting physical state.

This follows the spirit of isolating closed-loop adaptation mechanisms in
[Adapting Strong Receding-Horizon Quadruped Stair Policies](https://arxiv.org/abs/2612.40820);
and physical reference quality/continuous state in
[MimicNow](https://arxiv.org/abs/2612.39768). Neither method nor reported
success is reproduced. Prior sampled five receipts are diagnosis only, and
strict validation/test uses fresh seeds.

Data: `evidence/step_handoff_v52/historical_transients.json`. The fresh
native instrumentation also logs effective joint-target change, target
tracking error, actual contacts and instantaneous body envelope margins.
