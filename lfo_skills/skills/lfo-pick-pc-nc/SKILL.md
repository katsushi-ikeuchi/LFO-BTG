---
name: lfo-pick-pc-nc
description: >
  LfO standard manipulation skill PC-NC-a (PTG11, Pick-up): detaches an already
  grasped rigid object from a supporting surface along the detachment direction
  S (PC -> NC transition, A3 + B1 + B1). Hardware-independent and dual-arm
  capable via `arm_id` (ACTOR slot: 0=right, 1=left). Use when an object is
  already grasped on a table or fixture and must be lifted into free space.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: manipulation
  tags: [lfo, bimanual, pick, detach, pc-nc, ur5e-duct]
gap:
  requires:
    connector: [robot.get_tcp_pose, robot.movel, robot.stop_arm]
  allowed_tools:
    - robot.get_ee_pose
    - robot.go_to_pose_cartesian
    - robot.go_to_pose
    - robot.get_tcp_pose
    - robot.movel
    - robot.stop_arm
  exit_conditions:
    detached: Object lifted along the detachment direction into free space (NC state); `ee_pose_after` bound.
    failed: Motion was unreachable, cancelled, or timed out before reaching `goal_pose`.
  required_inputs:
    ee_pose_at_grasp: Se3Pose
  produces_outputs:
    ee_pose_after: Se3Pose
  canonical_scripts:
    - pick_detach: scripts/pick_detach.py
  examples:
    - title: Canonical pick-detach subgraph
      path: examples/canonical_subgraph.json
  streaming: false
---

# lfo-pick-pc-nc (PC-NC-a / PTG11)

Implements the **PC-NC-a (Pick-up)** skill-agent specification from
*Takamatsu, Saito, Ikeuchi et al. (IJRR), "Designing standard library of manipulation skill-agents for Learning-from-Observation"*.

## Contact-State Specification

- **Transition**: `PC (M=2, D=1, C=0) -> NC (M=3, D=0, C=0)`
- **Motion axis (`S`)**: Detachment -> Maintenance (**A3**): `if s == goal_s: stop()`
- **Orthogonal axes (`T, U`)**: Maintenance -> Maintenance (**B1, B1**): `if t == goal_t AND u == goal_u: stop()`
- **Combined rule**:
  ```text
  if s == goal_s AND t == goal_t AND u == goal_u: stop()
  ```

## Minsky Frame Parameters (where-to-do)

| Paper Slot | Script Parameter | Meaning |
|---|---|---|
| `ACTOR` | `arm_id` (`0`=right, `1`=left) | Which UR5e arm performs the detachment |
| `DTD` | `detach_dir` (`[dx, dy, dz]`) | Unit detachment direction in world frame (default `[0, 0, 1]`) |
| `EDC` | `lift_distance_m` | Distance to lift along `detach_dir` into NC free space (default `0.10` m) |

## Recommended Subgraph State Flow

```text
pick_detach ──detached──▶ (next manipulation skill, e.g. lfo-bring-nc-nc)
     └──failed──▶ abort
```
