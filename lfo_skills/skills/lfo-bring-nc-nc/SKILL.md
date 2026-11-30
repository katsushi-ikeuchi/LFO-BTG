---
name: lfo-bring-nc-nc
description: >
  LfO standard manipulation skill NC-NC (PTG12, Bring): moves a held rigid
  object through unconstrained free space from its current pose to a target
  pose (NC -> NC intrastate transition, A1 + B1 + B1). Hardware-independent and
  dual-arm capable via `arm_id` (ACTOR slot: 0=right, 1=left). Use when a
  grasped object must be transported in free space to a waypoint or pre-place /
  pre-insertion pose.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: motion
  tags: [lfo, bimanual, bring, transport, nc-nc, ur5e-duct]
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
    arrived: Held object reached the target pose in free space (NC state); `ee_pose_after` bound.
    failed: Target pose was unreachable or motion failed.
  required_inputs:
    target_pose: Se3Pose
  produces_outputs:
    ee_pose_after: Se3Pose
  canonical_scripts:
    - bring_to_pose: scripts/bring_to_pose.py
  examples:
    - title: Canonical free-space bring subgraph
      path: examples/canonical_subgraph.json
  streaming: false
---

# lfo-bring-nc-nc (NC-NC / PTG12)

Implements the **NC-NC (Bring)** skill-agent specification from
*Takamatsu, Saito, Ikeuchi et al. (IJRR)*.

## Contact-State Specification

- **Transition**: `NC (M=3, D=0, C=0) -> NC (M=3, D=0, C=0)`
- **Motion axis (`S`)**: Maintenance -> Maintenance (**A1**): `if s == goal_s: stop()`
- **Orthogonal axes (`T, U`)**: Maintenance -> Maintenance (**B1, B1**): `if t == goal_t AND u == goal_u: stop()`
- **Combined rule**:
  ```text
  if s == goal_s AND t == goal_t AND u == goal_u: stop()
  ```

## Minsky Frame Parameters (where-to-do)

| Paper Slot | Script Parameter | Meaning |
|---|---|---|
| `ACTOR` | `arm_id` (`0`=right, `1`=left) | Which arm carries the object |
| `EDC` | `target_pose` (`Se3Pose`) | Goal TCP pose in world frame |
| — | `velocity` | Linear speed cap in m/s (default `0.08`) |

## Recommended Subgraph State Flow

```text
bring_to_pose ──arrived──▶ (next skill, e.g. lfo-place-nc-pc or lfo-insert-nc-pr)
       └──failed──▶ abort
```
