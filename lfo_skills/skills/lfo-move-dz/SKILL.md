---
name: lfo-move-dz
description: >
  LfO mobile platform skill: raises or lowers the elevating lift platform
  carrying the manipulator along the Z axis by `dz_m` meters. Positive `dz_m`
  raises (+Z), negative lowers (-Z). Use when the robot base height must be
  adjusted to match a higher shelf or lower tabletop.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: locomotion
  tags: [lfo, mobile-base, platform, lift, dz, elevation]
gap:
  requires:
    connector: [base.get_pose, base.move_delta]
  allowed_tools:
    - base.get_pose
    - base.move_delta
  exit_conditions:
    arrived: Platform elevation changed along Z by `dz_m` meters; `base_pose_after` bound.
    failed: Lift motion exceeded stroke limits or failed.
  required_inputs: {}
  produces_outputs:
    base_pose_after: Se3Pose
    moved_dz_m: float
  canonical_scripts:
    - move_dz: scripts/move_dz.py
  examples:
    - title: Canonical mobile platform Z-elevation subgraph
      path: examples/canonical_subgraph.json
  streaming: false
---

# lfo-move-dz

Changes the height of the mobile lift platform along the Z axis by `dz_m` (meters).

## Parameters

| Parameter | Unit | Meaning |
|---|---|---|
| `dz_m` | meters (`m`) | Relative vertical lift (`+` up, `-` down) |

## Recommended Subgraph State Flow

```text
START ──▶ move_dz ──▶ arrived ──▶ END   (on_error: "failed")
```
