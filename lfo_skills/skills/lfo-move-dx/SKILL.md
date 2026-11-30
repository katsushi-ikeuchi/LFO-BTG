---
name: lfo-move-dx
description: >
  LfO mobile platform skill: translates the omnidirectional mobile base carrying
  the manipulator along the X axis (forward/backward) by `dx_m` meters. Positive
  `dx_m` moves forward (+X), negative moves backward (-X). Use when the mobile
  robot platform must reposition forward or backward to reach a workspace.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: locomotion
  tags: [lfo, mobile-base, platform, dx, translation]
gap:
  requires:
    connector: [base.get_pose, base.move_delta]
  allowed_tools:
    - base.get_pose
    - base.move_delta
  exit_conditions:
    arrived: Mobile base translated along X by `dx_m` meters; `base_pose_after` bound.
    failed: Base motion was blocked, out of workspace limits, or failed.
  required_inputs: {}
  produces_outputs:
    base_pose_after: Se3Pose
    moved_dx_m: float
  canonical_scripts:
    - move_dx: scripts/move_dx.py
  examples:
    - title: Canonical mobile base X-translation subgraph
      path: examples/canonical_subgraph.json
  streaming: false
---

# lfo-move-dx

Translates the mobile robot platform along the X axis by `dx_m` (meters).

## Parameters

| Parameter | Unit | Meaning |
|---|---|---|
| `dx_m` | meters (`m`) | Relative displacement along X (`+` forward, `-` backward) |

## Recommended Subgraph State Flow

```text
START ──▶ move_dx ──▶ arrived ──▶ END   (on_error: "failed")
```
