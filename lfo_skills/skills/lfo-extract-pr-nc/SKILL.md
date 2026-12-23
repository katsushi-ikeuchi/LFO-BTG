---
name: lfo-extract-pr-nc
description: >
  LfO industrial assembly skill PR-NC (Extraction / Pull-out from Hole): pulls
  a grasped peg, bolt, or flange completely out of a constrained hole (PR) into
  unconstrained free space (NC) along `extract_dir` (A1 + B8 + B8). Suppresses
  lateral drag forces f_t, f_u while inside the hole (BeforeTransition), then
  moves by position control to the free-space goal pose (AfterTransition).
  Dual-arm capable via `arm_id` (ACTOR slot: 0=right, 1=left). Use when
  extracting or pulling a peg, bolt, or part completely out of a mating hole.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: manipulation
  tags: [lfo, bimanual, extraction, assembly, force-feedback, pr-nc, ur5e-duct]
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
    extracted: Part extracted completely from the constrained hole (PR) into free space (NC) at the target goal; `ee_pose_after`, `extracted_distance_m`, and `final_extract_dir` bound.
    jammed: Lateral or axial force exceeded safety limit `force_limit_n` during extraction.
    failed: IK or motion command failed.
  required_inputs:
    ee_pose_before: Se3Pose
  produces_outputs:
    ee_pose_after: Se3Pose
    extracted_distance_m: float
    final_extract_dir: Vec3
  canonical_scripts:
    - extract_from_hole: scripts/extract_from_hole.py
  examples:
    - title: Canonical force-compliant hole-extraction subgraph
      path: examples/canonical_subgraph.json
  streaming: false
---

# lfo-extract-pr-nc (PR-NC)

Implements the **PR-NC (Peg/Part Extraction)** skill-agent specification from
*Takamatsu, Saito, Ikeuchi et al. (IJRR)* (p.11–13 Fig. 17 & Fig. 21,
Appendix p.28–29).

## Contact-State Specification

- **Transition**: `PR (M=1, D=0, C=2) -> NC (M=3, D=0, C=0)`
- **Motion axis (`S`)**: Maintenance -> Maintenance (**A1**): `if s == goal_s: stop()`
- **Two orthogonal axes (`T, U`)**: Constraint -> Maintenance (**B8, B8**):
  ```text
  if BeforeTransition:
      if |f_t| > delta_col: adjust()
      if |f_u| > delta_col: adjust()
  if AfterTransition:
      if s == goal_s AND t == goal_t AND u == goal_u: stop()
  ```
- **Phase split**:
  1. **BeforeTransition** (`moved < hole_exit_distance_m`): suppresses
     orthogonal constraint forces $f_t, f_u$ via compliant direction updates
     $\mathbf{c}_{t+1} = (\mathbf{c}_t + \Delta\mathbf{c}) / |\mathbf{c}_t + \Delta\mathbf{c}|$.
  2. **AfterTransition** (`moved >= hole_exit_distance_m`): constraints are
     released (NC state); finishes position-controlled travel to
     `goal_distance_m` (or optional `goal_pose`).

## Minsky Frame Parameters (where-to-do)

| Paper Slot | Script Parameter | Meaning |
|---|---|---|
| `ACTOR` | `arm_id` (`0`=right, `1`=left) | Arm holding the peg / bolt / flange |
| `S` ($\mathbf{c}_0$) | `extract_dir` (`[dx, dy, dz]`) | Unit extraction axis in world frame (default `[0, 0, 1]`) |
| Transition boundary | `hole_exit_distance_m` | Travel distance along `extract_dir` where the part clears the hole (default `0.06` m) |
| `goal_s` | `goal_distance_m` | Total extraction travel distance into free space (default `0.12` m) |
| $\Delta_{col}$ | `lateral_force_threshold_n` | Lateral force threshold triggering B8/B3 adjustment before exit (default `1.5` N) |

## Recommended Subgraph State Flow

Use the canonical script `scripts/<sg>/extract_from_hole.py` as-is
(materialized automatically — do NOT re-emit the script body). Do NOT declare a
`failed` node (`failed` lives only in `on_error`). Emit
`examples/canonical_subgraph.json`:

```text
START ──▶ extract_from_hole ──extracted──▶ extracted ──▶ END   (on_error: "failed")
                 └──jammed──▶ jammed ──▶ END
```
