---
name: lfo-wipe-pc1-pc1
description: >
  LfO standard manipulation skill PC1-PC1 (STG2, Wipe): slides a held object or
  tool across a contact surface along direction S while maintaining a target
  normal contact force f_c between delta_zero and delta_col along surface normal
  U (PC1 -> PC1 intrastate transition, A1 + B1 + B2). Dual-arm capable via
  `arm_id` (ACTOR slot: 0=right, 1=left). Use when wiping, polishing, or sliding
  an object along a table or workpiece surface without losing contact.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: manipulation
  tags: [lfo, bimanual, wipe, force-feedback, pc1-pc1, ur5e-duct]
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
    wiped: Target wipe distance reached while maintaining surface contact (PC1 state); `ee_pose_after` and `mean_normal_force_n` bound.
    detached: Contact was lost (f_u < delta_zero) during wiping.
    failed: Excessive normal force (f_u > delta_col) or IK/motion failure.
  required_inputs:
    contact_pose: Se3Pose
  produces_outputs:
    ee_pose_after: Se3Pose
    mean_normal_force_n: float
  canonical_scripts:
    - wipe_surface: scripts/wipe_surface.py
  examples:
    - title: Canonical force-regulated wipe subgraph
      path: examples/canonical_subgraph.json
  streaming: false
---

# lfo-wipe-pc1-pc1 (PC1-PC1 / STG2)

Implements the **PC1-PC1 (Wipe)** skill-agent specification from
*Takamatsu, Saito, Ikeuchi et al. (IJRR)* (p.12, Fig. 26, p.21–22 Eq. 3).

## Contact-State Specification

- **Transition**: `PC1 (M=2, D=1, C=0) -> PC1 (M=2, D=1, C=0)`
- **Motion axis (`S`)**: Maintenance -> Maintenance (**A1**): `if s == goal_s: stop()`
- **Orthogonal tangent axis (`T`)**: Maintenance -> Maintenance (**B1**): `if t == goal_t: stop()`
- **Surface normal axis (`U`)**: Detachment -> Detachment (**B2**):
  ```text
  if f_u > delta_col OR f_u < delta_zero: adjust()
  if s == goal_s AND t == goal_t: stop()
  ```
- **Target normal force** (Eq. 3): maintains normal force $f_u \approx f_c \in (\Delta_{zero}, \Delta_{col})$ by adjusting normal displacement $d_n$ along `surface_normal`.

## Minsky Frame Parameters (where-to-do)

| Paper Slot | Script Parameter | Meaning |
|---|---|---|
| `ACTOR` | `arm_id` (`0`=right, `1`=left) | Which arm performs the wipe |
| `S` | `wipe_dir` (`[dx, dy, dz]`) | Unit wipe direction parallel to surface (default `[1, 0, 0]`) |
| `U` ($\mathbf{n}$) | `surface_normal` (`[nx, ny, nz]`) | Outward surface normal in world frame (default `[0, 0, 1]`) |
| $f_c$ | `target_force_n` | Target normal contact force in N (default `6.0` N) |
| $\Delta_{zero}, \Delta_{col}$ | `delta_zero_n`, `delta_col_n` | Detachment / overload thresholds in N (default `1.0`, `18.0` N) |

## Recommended Subgraph State Flow

Use the canonical script `scripts/<sg>/wipe_surface.py` as-is (materialized automatically — do NOT re-emit the script body). Do NOT declare a `failed` node (`failed` lives only in `on_error`). Emit `examples/canonical_subgraph.json`:

```text
START ──▶ wipe_surface ──wiped──▶ wiped ──▶ END   (on_error: "failed")
               └──detached──▶ detached ──▶ END
```
