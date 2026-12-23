---
name: lfo-rotate-rv-rv
description: >
  LfO standard rotational skill RV-RV (PTG52, Door-adjust / Revolute Intrastate
  Rotation): rotates a grasped handle, door, or lever within revolute motion
  (RV -> RV intrastate transition, A1 + B3 + B3) along a curvilinear arc by a
  signed target angle `goal_angle_rad`, while updating both tangential
  direction and hand orientation and suppressing orthogonal constraint forces
  f_t, f_u. Dual-arm capable via `arm_id` (ACTOR slot: 0=right, 1=left). Use
  when adjusting the opening angle of a hinged door, lever, or rotary joint
  from an intermediate angle to another target angle.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: manipulation
  tags: [lfo, bimanual, rotation, door-adjust, force-feedback, rv-rv, ur5e-duct]
gap:
  requires:
    connector: [robot.get_tcp_pose, robot.get_tcp_force, robot.servol, robot.stop_arm]
  allowed_tools:
    - robot.get_ee_pose
    - robot.get_tcp_pose
    - robot.get_tcp_force
    - robot.servol
    - robot.stop_arm
  exit_conditions:
    adjusted: Target rotation angle `goal_angle_rad` reached along the constrained arc (RV state); `ee_pose_after`, `rotated_angle_rad`, and `final_tangent_dir` bound.
    failed: Force limit exceeded, arc stalled, or IK/motion failed.
  required_inputs:
    ee_pose_before: Se3Pose
  produces_outputs:
    ee_pose_after: Se3Pose
    rotated_angle_rad: float
    final_tangent_dir: Vec3
  canonical_scripts:
    - rotate_adjust: scripts/rotate_adjust.py
  examples:
    - title: Canonical force-compliant door-adjust subgraph
      path: examples/canonical_subgraph.json
  streaming: false
---

# lfo-rotate-rv-rv (RV-RV / PTG52)

Implements the **RV-RV (Door-adjust)** rotational intrastate skill-agent
specification from *Takamatsu, Saito, Ikeuchi et al. (IJRR)* (p.17–18,
p.21–22 Fig. 41).

## Contact-State Specification

- **Transition**: `RV (M=1, D=0, C=2) -> RV (M=1, D=0, C=2)`
- **Tangential rotation axis (`S`)**: Maintenance -> Maintenance (**A1**): `if s == goal_s: stop()`
- **Two orthogonal constrained axes (`T, U`)**: Constraint -> Constraint (**B3, B3**):
  ```text
  if |f_t| > delta_col: adjust()
  if |f_u| > delta_col: adjust()
  if s == goal_s: stop()
  ```
- **Arc & orientation update (Fig. 41)**: models finite rotation as
  infinitesimal tangential translations $\mathbf{c}_t$ corrected by orthogonal
  force feedback ($\mathbf{c}_{t+1} = (\mathbf{c}_t + \Delta\mathbf{c}) / |\mathbf{c}_t + \Delta\mathbf{c}|$),
  rotating the hand orientation by $\Delta\theta$ around `rotation_axis` at
  each step.

## Minsky Frame Parameters (where-to-do)

| Paper Slot | Script Parameter | Meaning |
|---|---|---|
| `ACTOR` | `arm_id` (`0`=right, `1`=left) | Which arm performs the rotational adjustment |
| `S` (axis) | `rotation_axis` (`[ax, ay, az]`) | Unit axis of rotation in world frame (default `[0, 0, 1]`) |
| $\mathbf{c}_0$ | `initial_tangent_dir` (`[tx, ty, tz]`) | Initial tangential motion direction for positive `goal_angle_rad` (default `[0, 1, 0]`) |
| `radius_m` | `radius_m` | Estimated lever arm radius from hinge to grasp point in m (`0.0` = pure in-place wrist rotation) |
| `goal_s` | `goal_angle_rad` | Signed target rotation angle in radians (default `0.35` rad ≈ 20°) |

## Recommended Subgraph State Flow

Use the canonical script `scripts/<sg>/rotate_adjust.py` as-is (materialized
automatically — do NOT re-emit the script body). Do NOT declare a `failed` node
(`failed` lives only in `on_error`). Emit `examples/canonical_subgraph.json`:

```text
START ──▶ rotate_adjust ──adjusted──▶ adjusted ──▶ END   (on_error: "failed")
```
