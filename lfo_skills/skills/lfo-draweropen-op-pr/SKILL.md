---
name: lfo-draweropen-op-pr
description: >
  LfO standard prismatic manipulation skill OP-PR (PTG31, Drawer-open /
  Prismatic Detach Translation): pulls a grasped drawer, sliding door, or
  seated peg out from a one-way prismatic stop (OP) into prismatic motion (PR)
  along direction S until reaching `goal_distance_m`, while suppressing
  orthogonal constraint forces f_t, f_u (A3 + B3 + B3). Dual-arm capable via
  `arm_id` (ACTOR slot: 0=right, 1=left). Use when opening a closed drawer or
  pulling a seated object along a 1-DOF linear track by a target distance.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: manipulation
  tags: [lfo, bimanual, prismatic, drawer-open, force-feedback, op-pr, ur5e-duct]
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
    opened: Target pull distance `goal_distance_m` reached along the prismatic axis (PR state); `ee_pose_after`, `moved_distance_m`, and `final_slide_dir` bound.
    failed: Force limit exceeded, rail jammed, or IK/motion failed.
  required_inputs:
    ee_pose_at_grasp: Se3Pose
  produces_outputs:
    ee_pose_after: Se3Pose
    moved_distance_m: float
    final_slide_dir: Vec3
  canonical_scripts:
    - drawer_open: scripts/drawer_open.py
  examples:
    - title: Canonical force-compliant drawer-open subgraph
      path: examples/canonical_subgraph.json
  streaming: false
---

# lfo-draweropen-op-pr (OP-PR / PTG31)

Implements the **OP-PR (Drawer-open)** prismatic manipulation skill-agent
specification from *Takamatsu, Saito, Ikeuchi et al. (IJRR)* (p.12–13 Fig. 21,
p.18, p.20–21, p.28).

## Contact-State Specification

- **Transition**: `OP (M=0, D=1, C=2) -> PR (M=1, D=0, C=2)`
- **Motion axis (`S`)**: Detachment -> Maintenance (**A3**): `if s == goal_s: stop()`
- **Two orthogonal constrained axes (`T, U`)**: Constraint -> Constraint (**B3, B3**):
  ```text
  if |f_t| > delta_col: adjust()
  if |f_u| > delta_col: adjust()
  if s == goal_s: stop()
  ```
- **Direction update (p.21)**: updates the estimated feasible translation
  direction $\mathbf{c}_t$ via $\mathbf{c}_{t+1} = (\mathbf{c}_t + \Delta\mathbf{c}) / |\mathbf{c}_t + \Delta\mathbf{c}|$
  to suppress orthogonal constraint forces $f_t, f_u$ while keeping hand
  orientation fixed.

## Minsky Frame Parameters (where-to-do)

| Paper Slot | Script Parameter | Meaning |
|---|---|---|
| `ACTOR` | `arm_id` (`0`=right, `1`=left) | Which arm pulls the drawer |
| `S` ($\mathbf{c}_0$) | `pull_dir` (`[dx, dy, dz]`) | Initial unit pull direction in world frame (default `[-1, 0, 0]`) |
| `goal_s` | `goal_distance_m` | Target opening distance along the prismatic track in m (default `0.20`) |
| $\Delta_{col}$ | `constraint_force_threshold_n` | Orthogonal force threshold triggering B3 direction adjustment in N (default `1.5`) |

## Recommended Subgraph State Flow

Use the canonical script `scripts/<sg>/drawer_open.py` as-is (materialized
automatically — do NOT re-emit the script body). Do NOT declare a `failed` node
(`failed` lives only in `on_error`). Emit `examples/canonical_subgraph.json`:

```text
START ──▶ drawer_open ──opened──▶ opened ──▶ END   (on_error: "failed")
```
