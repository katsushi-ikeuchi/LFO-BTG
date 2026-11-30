---
name: lfo-rotate-dt
description: >
  LfO mobile platform skill: rotates the mobile base carrying the manipulator
  in place by `dt_deg` degrees. Positive `dt_deg` rotates RIGHT (clockwise from
  above); negative `dt_deg` rotates LEFT (counter-clockwise from above). Use
  when the mobile robot platform must turn to face another station or angle.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: locomotion
  tags: [lfo, mobile-base, platform, rotate, yaw, degrees]
gap:
  requires:
    connector: [base.get_pose, base.move_delta]
  allowed_tools:
    - base.get_pose
    - base.move_delta
  exit_conditions:
    rotated: Mobile base rotated by `dt_deg` degrees; `base_pose_after` bound.
    failed: Base rotation was blocked or failed.
  required_inputs: {}
  produces_outputs:
    base_pose_after: Se3Pose
    rotated_dt_deg: float
  canonical_scripts:
    - rotate_dt: scripts/rotate_dt.py
  examples:
    - title: Canonical mobile base yaw-rotation subgraph
      path: examples/canonical_subgraph.json
  streaming: false
---

# lfo-rotate-dt

Rotates the mobile robot platform in place by `dt_deg` (degrees).

## Parameters

| Parameter | Unit | Convention |
|---|---|---|
| `dt_deg` | degrees (`deg`) | **`+` = right (clockwise)**, **`-` = left (counter-clockwise)** |

## Recommended Subgraph State Flow

```text
START ──▶ rotate_dt ──▶ rotated ──▶ END   (on_error: "failed")
```
