---
name: lfo-grasp-passive-force-hx5
description: >
  [PREFERRED for power grasp] Executes the RSS-trained Passive-force closure SAC policy
  (hx5_rss_passive_force.npz) on the 20-DOF Robotis HX5-D20 right or left hand. Use for
  side-approach enveloping power grasping of cylindrical objects, cans, bottles, or medium boxes
  (diameter 3.5-7.0 cm) using all 5 fingers + palm at any room coordinates.
gap:
  exit_conditions:
    grasped: Enveloping passive-force power grasp achieved.
    not_grasped: Finger effort below min_effort_n threshold after SAC closing.
    failed: Hand state tool unavailable or execution error.
---

# lfo-grasp-passive-force-hx5

Closes the 20-DOF Robotis HX5-D20 5-finger hand (`arm_id=0` right / `arm_id=1` left)
in a **Passive-force closure** (side-approach cylindrical/box power grasp, Saito et al. 2022 / LfO 2.0 Ch. 3)
using the RSS GPU-parallel trained SAC policy (`hx5_rss_passive_force.npz`).

- **Observation**: 64-D palm-local coordinates (room- and arm-pose-invariant).
- **Size range**: Diameter 3.5 cm - 7.0 cm cans, bottles, and boxes.
- **Left-hand support**: Automatic palm-local Y mirroring when `arm_id == 1`.

## Inputs

| Name | Type | Default | Description |
|---|---|---|---|
| `target_object_pos` | `list[float]` | `[0.0, 0.0, 0.0]` | Perceived 3D world position of the target centroid (m). |
| `object_half_size` | `list[float]` | `[0.028, 0.028, 0.060]` | Approximate `[radius, radius, half_height]` (m). |
| `max_steps` | `int` | `50` | Maximum SAC control iterations. |
| `effort_threshold` | `float` | `20.0` | Total finger torque threshold for enveloping grasp detection. |
| `arm_id` | `int` | `0` | `0` = right hand, `1` = left hand (zero-shot mirror). |
| `min_effort_n` | `float` | `15.0` | Minimum total finger effort to return `"grasped"`. |
| `apply_preshape` | `bool` | `False` | If `True`, move fingers to canonical Passive-force preshape before closing. |

## Outputs

| Name | Type | Description |
|---|---|---|
| `route` | `str` | `"grasped"` or `"not_grasped"`. |
| `grasp_steps` | `int` | Number of SAC control iterations executed. |
| `total_finger_effort` | `float` | Sum of absolute measured finger joint torques at completion. |
| `final_finger_q` | `list[float]` | Final 20-DOF finger joint angles (rad). |
