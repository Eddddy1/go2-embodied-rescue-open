# Architecture

```mermaid
flowchart LR
  A[Observed scan] --> B[Validate scan and occupancy]
  C[External measured pose and velocity] --> D[Freshness and validity gate]
  E[Conservative terrain evidence] --> D
  B --> F[Observed free-space map]
  F --> G[A* global path]
  D --> G
  G --> H[DWA trajectory and braking checks]
  H --> I[Offline command intent]
  D -->|invalid| J[Requested stop]
  H -->|inadmissible| J
```

This is the architecture of the extracted offline navigation subset, not the complete historical neural policy. Supported map cells mean positive traversability evidence, not merely absence of a planar LiDAR hit. Unknown or out-of-map cells cannot be treated as drivable. Reduced scan returns remain uncertain unless explicitly classified. The terrain gate requires independently established support/clearance evidence.

The local planner uses estimated pose/velocity, tests a rotated rectangular footprint, and evaluates velocity candidates with acceleration and braking limits. Those geometric and dynamic bounds are development assumptions, not certified robot-specific values. The navigation adapter uses externally supplied measurements and bounded timestamp age; command preparation can emit a stop request, not a guaranteed physical stop. No network or actuator publisher is included.

The historical learning route used MuJoCo, camera and LiDAR features, recurrent navigation and a locomotion policy. The original weights, training inputs and simulator contracts are not part of this candidate. The next implementation milestone is a separately licensed, reproducible task/asset bundle and a comparison between learned and classical navigation using identical conditions.

## Reproducible physics benchmark

The benchmark separately combines known-layout obstacle occupancy and simulator pose with A* global planning, proportional body-frame waypoint tracking, the public 45-feature PPO velocity actor, named 12-joint PD torque control, and native MuJoCo physics at 500 Hz. Its oracle-map assumption is explicit; the separate DWA prototype is not invoked. No real-hardware transport exists. See [results](RESULTS.md) and [asset provenance](ASSETS.md).
