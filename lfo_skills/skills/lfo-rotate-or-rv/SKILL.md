---
name: lfo-rotate-or-rv
description: >
  LfO standard rotational skill OR-RV (PTG51, Door-open / Revolute Detach
  Rotation): rotates a grasped handle, door, or lever from a one-way rotational
  stop (OR) into revolute motion (RV) along a curvilinear arc until reaching
  `goal_angle_rad`, while updating both tangential direction and hand
  orientation and suppressing orthogonal constraint forces f_t, f_u (A3 + B3 +
  B3). Dual-arm capable via `arm_id` (0=right, 1=left). Use when opening a
  hinged door, rotating a lever, or loosening a fastener by a target angle.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: manipulation
  tags: [lfo, bimanual, rotation, door-open, force-feedback, or-rv, ur5e-duct]
gap:
  requires:
    connector: [robot.get_tcp_pose, robot.get_tcp_force, robot.servol, robot.stop_arm]
  exit_conditions:
    rotated: Target rotation angle `goal_angle_rad` reached along the constrained arc (RV state); `ee_pose_after` and `rotated_angle_rad` bound.
    failed: Force limit exceeded, arc stalled, or IK/motion failed.
  required_inputs:
    ee_pose_at_grasp: Se3Pose
  produces_outputs:
    ee_pose_after: Se3Pose
    rotated_angle_rad: float
  canonical_scripts:
    - rotate_open: scripts/rotate_open.py
  streaming: false
---

# lfo-rotate-or-rv (OR-RV / PTG51)

Implements the **OR-RV (Door-open)** rotational skill-agent specification from
*Takamatsu, Saito, Ikeuchi et al. (IJRR)* (p.17, p.21 Fig. 41–43).

## Contact-State Specification

- **Transition**: `OR (M=0, D=1, C=2) -> RV (M=1, D=0, C=2)`
- **Tangential rotation axis (`S`)**: Detachment -> Maintenance (**A3**): `if s == goal_s: stop()`
- **Two orthogonal constrained axes (`T, U`)**: Constraint -> Constraint (**B3, B3**):
  ```text
  if f_t > delta_col: adjust()
  if f_u > delta_col: adjust()
  if s == goal_s: stop()
  ```
- **Arc & orientation update (Fig. 41)**: models the finite rotation as infinitesimal tangential translations $\mathbf{c}_t$ corrected by orthogonal force feedback ($\mathbf{c}_{t+1} = (\mathbf{c}_t + \Delta\mathbf{c})/|\mathbf{c}_t + \Delta\mathbf{c}|$), rotating the hand orientation by $\Delta\theta$ around the rotation axis at each step.

## Minsky Frame Parameters (where-to-do)

| Paper Slot | Script Parameter | Meaning |
|---|---|---|
| `ACTOR` | `arm_id` (`0`=right, `1`=left) | Which arm performs the rotation |
| `S` (axis) | `rotation_axis` (`[ax, ay, az]`) | Unit axis of rotation in world frame (default `[0, 0, 1]`) |
| $\mathbf{c}_0$ | `initial_tangent_dir` (`[tx, ty, tz]`) | Initial tangential motion direction (default `[0, 1, 0]`) |
| `radius_m` | `radius_m` | Estimated lever arm radius from hinge to grasp point in m (`0.0` = pure in-place wrist rotation) |
| `goal_s` | `goal_angle_rad` | Target rotation angle in radians (default `0.785` rad ≈ 45°) |

## Recommended Subgraph State Flow

```text
rotate_open ──rotated──▶ (next skill or done)
     └──failed──▶ abort
```
