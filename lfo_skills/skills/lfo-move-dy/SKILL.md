---
name: lfo-move-dy
description: >
  LfO mobile platform skill: translates the omnidirectional mobile base carrying
  the manipulator along the Y axis (left/right) by `dy_m` meters. Positive
  `dy_m` moves along +Y, negative moves along -Y. Use when the mobile robot
  platform must strafe left or right relative to a desk or station.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: locomotion
  tags: [lfo, mobile-base, platform, dy, translation]
gap:
  requires:
    connector: [base.get_pose, base.move_delta]
  allowed_tools:
    - base.get_pose
    - base.move_delta
  exit_conditions:
    arrived: Mobile base translated along Y by `dy_m` meters; `base_pose_after` bound.
    failed: Base motion was blocked, out of workspace limits, or failed.
  required_inputs: {}
  produces_outputs:
    base_pose_after: Se3Pose
    moved_dy_m: float
  canonical_scripts:
    - move_dy: scripts/move_dy.py
  examples:
    - title: Canonical mobile base Y-translation subgraph
      path: examples/canonical_subgraph.json
  streaming: false
---

# lfo-move-dy

Translates the mobile robot platform along the Y axis by `dy_m` (meters).

## Parameters

| Parameter | Unit | Meaning |
|---|---|---|
| `dy_m` | meters (`m`) | Relative displacement along Y (`+` left / `+Y`, `-` right / `-Y`) |

## Recommended Subgraph State Flow

```text
START ──▶ move_dy ──▶ arrived ──▶ END   (on_error: "failed")
```
