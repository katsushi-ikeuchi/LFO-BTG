---
name: lfo-grasp-passive-form-hx5
description: >
  [PREFERRED for door levers and handles] Executes the RSS-trained Passive-form / Lazy closure
  SAC policy (hx5_rss_passive_form.npz) on the 20-DOF Robotis HX5-D20 right or left hand. Use for
  grasping horizontal door levers and handles with narrow back clearance (~5.9 cm) via 4-finger
  core hooking + non-jamming thumb enclosure at any room coordinates.
gap:
  exit_conditions:
    grasped: 4-finger passive-form hook closure established around the lever/handle core.
    not_grasped: Finger effort below min_effort_n threshold after SAC closing.
    failed: Hand state tool unavailable or execution error.
---

# lfo-grasp-passive-form-hx5

Closes the 20-DOF Robotis HX5-D20 5-finger hand (`arm_id=0` right / `arm_id=1` left)
in a **Passive-form / Lazy closure** (Saito et al. 2022 / LfO 2.0 Ch. 3, Fig. 3.7(c))
designed for horizontal door levers and appliance handles with narrow back clearance (~5.9 cm).

- **Observation**: 64-D palm-local coordinates (works identically at any room/door location such as `[4.48, 8.02, 1.00]`).
- **Behavior**: 4 fingers curl behind and underneath the lever core to transmit downward unlatching torque (`>= 15 deg`) and pulling force without air-grasping; thumb encloses gently without jamming.

## Inputs

| Name | Type | Default | Description |
|---|---|---|---|
| `target_object_pos` | `list[float]` | `[0.0, 0.0, 0.0]` | Perceived 3D world position of the lever/handle bar center (m). |
| `object_half_size` | `list[float]` | `[0.075, 0.015, 0.015]` | Approximate lever bar half-extents `[half_len, half_d, half_h]` (m). |
| `max_steps` | `int` | `50` | Maximum SAC control iterations. |
| `effort_threshold` | `float` | `14.0` | Total finger torque threshold for hooked closure detection. |
| `arm_id` | `int` | `0` | `0` = right hand, `1` = left hand (zero-shot mirror). |
| `min_effort_n` | `float` | `10.0` | Minimum total finger effort to return `"grasped"`. |
| `apply_preshape` | `bool` | `False` | If `True`, move fingers to canonical Passive-form preshape before closing. |

## Outputs

| Name | Type | Description |
|---|---|---|
| `route` | `str` | `"grasped"` or `"not_grasped"`. |
| `grasp_steps` | `int` | Number of SAC control iterations executed. |
| `total_finger_effort` | `float` | Sum of absolute measured finger joint torques at completion. |
| `final_finger_q` | `list[float]` | Final 20-DOF finger joint angles (rad). |
