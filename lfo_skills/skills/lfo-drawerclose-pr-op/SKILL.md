---
name: lfo-drawerclose-pr-op
description: >
  LfO standard prismatic manipulation skill PR-OP (PTG33, Drawer-close /
  Prismatic Force-Terminated Translation): pushes a grasped drawer, sliding
  door, or partially inserted peg along its 1-DOF prismatic axis S while
  suppressing orthogonal constraint forces f_t, f_u (B3 + B3) until opposing
  drag force exceeds delta_zero (PR -> OP transition, A2). Dual-arm capable via
  `arm_id` (ACTOR slot: 0=right, 1=left). Use when closing a drawer or pushing
  a constrained object along a linear track until a physical stop is felt.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: manipulation
  tags: [lfo, bimanual, prismatic, drawer-close, force-feedback, pr-op, ur5e-duct]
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
    closed: Physical prismatic stop detected via opposing drag force f_s > delta_zero (OP state); `ee_pose_after`, `moved_distance_m`, `final_drag_force_n`, and `final_slide_dir` bound.
    failed: Max travel distance reached without stop, force limit exceeded, or IK/motion failed.
  required_inputs:
    ee_pose_before: Se3Pose
  produces_outputs:
    ee_pose_after: Se3Pose
    moved_distance_m: float
    final_drag_force_n: float
    final_slide_dir: Vec3
  canonical_scripts:
    - drawer_close: scripts/drawer_close.py
  examples:
    - title: Canonical force-terminated drawer-close subgraph
      path: examples/canonical_subgraph.json
  streaming: false
---

# lfo-drawerclose-pr-op (PR-OP / PTG33)

Implements the **PR-OP (Drawer-close)** prismatic manipulation skill-agent
specification from *Takamatsu, Saito, Ikeuchi et al. (IJRR)* (p.12–13 Fig. 21,
p.18, p.20–21 Fig. 38–40, p.28).

## Contact-State Specification

- **Transition**: `PR (M=1, D=0, C=2) -> OP (M=0, D=1, C=2)`
- **Motion axis (`S`)**: Maintenance -> Detachment (**A2**): `if f_s > delta_zero: stop()`
- **Two orthogonal constrained axes (`T, U`)**: Constraint -> Constraint (**B3, B3**):
  ```text
  if |f_t| > delta_col: adjust()
  if |f_u| > delta_col: adjust()
  if f_s > delta_zero: stop()
  ```
- **Direction update (p.21)**: updates the estimated feasible translation
  direction $\mathbf{c}_t$ via $\mathbf{c}_{t+1} = (\mathbf{c}_t + \Delta\mathbf{c}) / |\mathbf{c}_t + \Delta\mathbf{c}|$
  to suppress orthogonal constraint forces $f_t, f_u$ until sustained opposing
  drag force $f_s > \Delta_{zero}$ confirms the physical stop.

## Minsky Frame Parameters (where-to-do)

| Paper Slot | Script Parameter | Meaning |
|---|---|---|
| `ACTOR` | `arm_id` (`0`=right, `1`=left) | Which arm closes the drawer |
| `S` ($\mathbf{c}_0$) | `push_dir` (`[dx, dy, dz]`) | Initial unit push direction in world frame (default `[1, 0, 0]`) |
| $\Delta_{zero}$ | `stop_force_threshold_n` | Opposing drag force threshold in N signaling closed stop (default `3.0`) |
| $\Delta_{col}$ | `constraint_force_threshold_n` | Orthogonal force threshold triggering B3 direction adjustment in N (default `1.5`) |

## Recommended Subgraph State Flow

Use the canonical script `scripts/<sg>/drawer_close.py` as-is (materialized
automatically — do NOT re-emit the script body). Do NOT declare a `failed` node
(`failed` lives only in `on_error`). Emit `examples/canonical_subgraph.json`:

```text
START ──▶ drawer_close ──closed──▶ closed ──▶ END   (on_error: "failed")
```
