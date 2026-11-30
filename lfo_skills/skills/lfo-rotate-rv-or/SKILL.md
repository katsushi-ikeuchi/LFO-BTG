---
name: lfo-rotate-rv-or
description: >
  LfO standard rotational skill RV-OR (PTG53, Door-close / Revolute
  Force-Terminated Rotation): rotates a grasped handle, door, or fastener in
  revolute motion (RV) along a curvilinear arc while suppressing orthogonal
  constraint forces f_t, f_u (B3 + B3) until opposing tangential force exceeds
  delta_zero (RV -> OR transition, A2). Dual-arm capable via `arm_id` (0=right,
  1=left). Use when closing a hinged door or rotating a lever/fastener until a
  physical stop is felt.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: manipulation
  tags: [lfo, bimanual, rotation, door-close, force-feedback, rv-or, ur5e-duct]
gap:
  requires:
    connector: [robot.get_tcp_pose, robot.get_tcp_force, robot.servol, robot.stop_arm]
  exit_conditions:
    closed: Physical rotational stop detected via opposing tangential force f_s > delta_zero (OR state); `ee_pose_after` and `rotated_angle_rad` bound.
    failed: Max rotation angle reached without stop, force limit exceeded, or IK/motion failed.
  required_inputs:
    ee_pose_before: Se3Pose
  produces_outputs:
    ee_pose_after: Se3Pose
    rotated_angle_rad: float
  canonical_scripts:
    - rotate_until_stop: scripts/rotate_until_stop.py
  streaming: false
---

# lfo-rotate-rv-or (RV-OR / PTG53)

Implements the **RV-OR (Door-close)** rotational skill-agent specification from
*Takamatsu, Saito, Ikeuchi et al. (IJRR)* (p.17, p.21).

## Contact-State Specification

- **Transition**: `RV (M=1, D=0, C=2) -> OR (M=0, D=1, C=2)`
- **Tangential rotation axis (`S`)**: Maintenance -> Detachment (**A2**): `if f_s > delta_zero: stop()`
- **Two orthogonal constrained axes (`T, U`)**: Constraint -> Constraint (**B3, B3**):
  ```text
  if f_t > delta_col: adjust()
  if f_u > delta_col: adjust()
  if f_s > delta_zero: stop()
  ```

## Minsky Frame Parameters (where-to-do)

| Paper Slot | Script Parameter | Meaning |
|---|---|---|
| `ACTOR` | `arm_id` (`0`=right, `1`=left) | Which arm performs the closing rotation |
| `S` (axis) | `rotation_axis` (`[ax, ay, az]`) | Unit axis of rotation in world frame (default `[0, 0, -1]`) |
| $\mathbf{c}_0$ | `initial_tangent_dir` (`[tx, ty, tz]`) | Initial tangential motion direction (default `[0, -1, 0]`) |
| $\Delta_{zero}$ | `stop_force_threshold_n` | Opposing tangential force threshold in N (default `3.0` N) |
| $\Delta_{col}$ | `constraint_force_threshold_n` | Orthogonal force threshold triggering B3 adjustment (default `1.5` N) |

## Recommended Subgraph State Flow

```text
rotate_until_stop ──closed──▶ (release / done)
        └──failed──▶ abort
```
