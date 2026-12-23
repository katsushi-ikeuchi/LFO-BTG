---
name: lfo-grasp-hx5
description: >
  [LEGACY] Backwards-compatible wrapper for the old tabletop size_cal2.py (active_size.zip)
  policy (fixed tabletop world coords around [0, -0.5, 0.515], right hand only).
  Do NOT select for new tasks; instead use the PREFERRED RSS wrist-local skills:
  lfo-grasp-active-force-hx5 (precision pinch), lfo-grasp-passive-force-hx5 (cylindrical/box power grasp),
  or lfo-grasp-passive-form-hx5 (door levers/handles).
gap:
  exit_conditions:
    grasped: Force-balanced multi-finger grasp achieved via size_cal2.py SAC policy.
    not_grasped: Finger effort below min_effort_n threshold after SAC closing.
    failed: Hand state tool unavailable or execution error.
---

# lfo-grasp-hx5

Closes the 20-DOF Robotis HX5-D20 5-finger hand around a perceived target object
by running the trained `size_cal2.py` (`active_size.zip`) SAC policy in closed loop.

## Inputs

| Name | Type | Default | Description |
|---|---|---|---|
| `target_object_pos` | `list[float]` | `[0.0, -0.5, 0.515]` | Perceived 3D position of the grasp target (m, from RGB-D). |
| `object_half_size` | `list[float]` | `[0.015, 0.015, 0.060]` | Perceived object half-extents `[dx, dy, dz]` (m). |
| `max_steps` | `int` | `45` | Maximum SAC control iterations. |
| `effort_threshold` | `float` | `0.45` | Total finger torque threshold for force-balanced grasp detection. |

## Outputs

| Name | Type | Description |
|---|---|---|
| `route` | `str` | `"grasped"` when force-balanced grasp is achieved. |
| `grasp_steps` | `int` | Number of SAC control iterations executed. |
| `total_finger_effort` | `float` | Sum of absolute measured finger joint torques at grasp completion. |
| `final_finger_q` | `list[float]` | Final 20-DOF finger joint angles (rad). |
