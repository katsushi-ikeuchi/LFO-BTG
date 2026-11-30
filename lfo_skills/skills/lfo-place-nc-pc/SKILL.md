---
name: lfo-place-nc-pc
description: >
  LfO standard manipulation skill NC-PC-a (PTG13, Place): moves a held rigid
  object along the attach direction S until wrist force feedback detects surface
  contact (f_s > delta_zero) (NC -> PC transition, A2 + B1 + B1). Dual-arm
  capable via `arm_id` (0=right, 1=left). Use when placing a held object onto a
  table or fixture surface with force-terminated contact instead of blind
  position control.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: manipulation
  tags: [lfo, bimanual, place, force-feedback, nc-pc, ur5e-duct]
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
    contacted: Surface contact detected via opposing force f_s > delta_zero (PC state); `contact_pose` and `peak_force_n` bound.
    failed: Travel limit reached without contact, force limit exceeded, or IK/motion failed.
  required_inputs:
    ee_pose_before: Se3Pose
  produces_outputs:
    contact_pose: Se3Pose
    peak_force_n: float
  canonical_scripts:
    - place_until_contact: scripts/place_until_contact.py
  examples:
    - title: Canonical force-terminated place subgraph
      path: examples/canonical_subgraph.json
  streaming: false
---

# lfo-place-nc-pc (NC-PC-a / PTG13)

Implements the **NC-PC-a (Place)** skill-agent specification from
*Takamatsu, Saito, Ikeuchi et al. (IJRR)* (Fig. 13 & Fig. 34–36).

## Contact-State Specification

- **Transition**: `NC (M=3, D=0, C=0) -> PC (M=2, D=1, C=0)`
- **Motion axis (`S`)**: Maintenance -> Detachment (**A2**): `if f_s > delta_zero: stop()`
- **Orthogonal axes (`T, U`)**: Maintenance -> Maintenance (**B1, B1**): hold `t == goal_t`, `u == goal_u`
- **Combined rule**:
  ```text
  if f_s > delta_zero AND t == goal_t AND u == goal_u: stop()
  ```

## Minsky Frame Parameters (where-to-do)

| Paper Slot | Script Parameter | Meaning |
|---|---|---|
| `ACTOR` | `arm_id` (`0`=right, `1`=left) | Which arm places the object |
| `ATD` | `attach_dir` (`[dx, dy, dz]`) | Unit attach direction in world frame (default `[0, 0, -1]`) |
| $\Delta_{zero}$ | `force_threshold_n` | Opposing contact force threshold in N (default `2.5` N) |
| $\Delta_{col}$ | `force_limit_n` | Safety abort threshold in N (default `20.0` N) |

## Recommended Subgraph State Flow

Use the canonical script `scripts/<sg>/place_until_contact.py` as-is (materialized automatically — do NOT re-emit the script body). Do NOT declare a `failed` node (`failed` lives only in `on_error`). Emit `examples/canonical_subgraph.json`:

```text
START ──▶ place_until_contact ──▶ contacted ──▶ END   (on_error: "failed")
```
