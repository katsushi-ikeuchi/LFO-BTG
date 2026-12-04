---
name: lfo-grasp-axial-hx5
description: >
  Executes a 20-DOF axial vise grasp (thumb opposing 4 flat fingers along the
  object's longitudinal axis) on the Robotis HX5-D20 right or left hand, with
  finger-effort handshake verification for safe dual-robot handover. Use when
  grasping or locking the free end of an elongated object axially with HX5-D20.
gap:
  exit_conditions:
    grasped: Axial 5-finger grasp achieved and verified above min_effort_n.
    not_grasped: Measured finger effort below min_effort_n (grasp not confirmed).
    failed: Tool unavailable or execution error.
---

# lfo-grasp-axial-hx5

Closes the 20-DOF Robotis HX5-D20 hand (right or mirrored left hand) in a flat-finger
axial vise grasp so the thumb opposes the four fingers cleanly along a bar or tool axis.
Also supports a `"lock"` mode to smoothly tighten the grip after reorientation.

## Inputs

| Name | Type | Default | Description |
|---|---|---|---|
| `arm_id` | `int` | `1` | Robot arm / hand index (`0` = right robot, `1` = left robot). |
| `mode` | `str` | `"grasp"` | `"grasp"` for full axial closing, `"lock"` for incremental grip tightening. |
| `q_mcp` | `float` | `0.64` | Target MCP angle for the 4 fingers (rad). |
| `q_pip` | `float` | `0.38` | Target PIP angle for the 4 fingers (rad). |
| `q_dip` | `float` | `0.24` | Target DIP angle for the 4 fingers (rad). |
| `q_t2` | `float` | `0.76` | Target thumb proximal flexion (rad). |
| `q_t3` | `float` | `0.52` | Target thumb distal flexion (rad). |
| `steps` | `int` | `25` | Number of smooth interpolation steps. |
| `min_effort_n` | `float` | `5.0` | Minimum total finger effort required to report `"grasped"` (handover handshake). |

## Outputs

| Name | Type | Description |
|---|---|---|
| `route` | `str` | `"grasped"` when `total_finger_effort >= min_effort_n`, else `"failed"`. |
| `total_finger_effort` | `float` | Sum of absolute measured finger joint torques after closing. |
| `final_finger_q` | `list[float]` | Final 20-DOF finger joint targets (rad). |
