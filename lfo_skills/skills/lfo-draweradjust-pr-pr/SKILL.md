---
name: lfo-draweradjust-pr-pr
description: >
  LfO standard prismatic manipulation skill PR-PR (PTG32, Drawer-adjust /
  Prismatic Intrastate Translation): translates a grasped drawer, sliding door,
  or partially inserted peg along its 1-DOF prismatic axis S from one prismatic
  position to another (PR -> PR intrastate transition, A1 + B3 + B3) until
  reaching `goal_distance_m`, while suppressing orthogonal constraint forces
  f_t, f_u. Dual-arm capable via `arm_id` (ACTOR slot: 0=right, 1=left). Use
  when adjusting the opening depth of a drawer or sliding a constrained object
  partway along a linear track.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: manipulation
  tags: [lfo, bimanual, prismatic, drawer-adjust, force-feedback, pr-pr, ur5e-duct]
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
    adjusted: Target translation `goal_distance_m` reached along the prismatic axis (PR state); `ee_pose_after`, `moved_distance_m`, and `final_slide_dir` bound.
    failed: Force limit exceeded, rail jammed, or IK/motion failed.
  required_inputs:
    ee_pose_before: Se3Pose
  produces_outputs:
    ee_pose_after: Se3Pose
    moved_distance_m: float
    final_slide_dir: Vec3
  canonical_scripts:
    - drawer_adjust: scripts/drawer_adjust.py
  examples:
    - title: Canonical force-compliant drawer-adjust subgraph
      path: examples/canonical_subgraph.json
  streaming: false
---

# lfo-draweradjust-pr-pr (PR-PR / PTG32)

Implements the **PR-PR (Drawer-adjust)** prismatic intrastate skill-agent
specification from *Takamatsu, Saito, Ikeuchi et al. (IJRR)* (p.16–17 Fig. 31,
p.18, p.20–21 Fig. 37, p.32).

## Contact-State Specification

- **Transition**: `PR (M=1, D=0, C=2) -> PR (M=1, D=0, C=2)`
- **Motion axis (`S`)**: Maintenance -> Maintenance (**A1**): `if s == goal_s: stop()`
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
| `ACTOR` | `arm_id` (`0`=right, `1`=left) | Which arm adjusts the drawer |
| `S` ($\mathbf{c}_0$) | `slide_dir` (`[dx, dy, dz]`) | Initial unit slide direction in world frame (default `[1, 0, 0]`) |
| `goal_s` | `goal_distance_m` | Signed target displacement along `slide_dir` in m (default `0.10`) |
| $\Delta_{col}$ | `constraint_force_threshold_n` | Orthogonal force threshold triggering B3 direction adjustment in N (default `1.5`) |

## Recommended Subgraph State Flow

Use the canonical script `scripts/<sg>/drawer_adjust.py` as-is (materialized
automatically — do NOT re-emit the script body). Do NOT declare a `failed` node
(`failed` lives only in `on_error`). Emit `examples/canonical_subgraph.json`:

```text
START ──▶ drawer_adjust ──adjusted──▶ adjusted ──▶ END   (on_error: "failed")
```
