---
name: lfo-grasp-active-force-hx5
description: >
  [PREFERRED over legacy lfo-grasp-hx5] Executes the RSS-trained Active-force closure SAC policy
  (hx5_rss_active_force.npz) on the 20-DOF Robotis HX5-D20 right or left hand. Use for precision
  fingertip pinch grasping of 3.5-7.0 cm tabletop objects (cubes, spheres, small cylinders, cups)
  at any room coordinates with upright orientation preservation.
gap:
  exit_conditions:
    grasped: Force-balanced active-force pinch grasp achieved.
    not_grasped: Finger effort below min_effort_n threshold after SAC closing.
    failed: Hand state tool unavailable or execution error.
---

# lfo-grasp-active-force-hx5

Closes the 20-DOF Robotis HX5-D20 5-finger hand (`arm_id=0` right / `arm_id=1` left)
in an **Active-force closure** (precision fingertip pinch, Saito et al. 2022 / LfO 2.0 Ch. 3)
using the RSS GPU-parallel trained SAC policy (`hx5_rss_active_force.npz`).

- **Observation**: 64-D palm-local coordinates (completely invariant to room location & arm pose).
- **Size range**: 3.5 cm - 7.0 cm objects (also generalizes zero-shot to spheres, cylinders, and tall boxes).
- **Left-hand support**: Automatic palm-local Y mirroring when `arm_id == 1`.

## Inputs

| Name | Type | Default | Description |
|---|---|---|---|
| `target_object_pos` | `list[float]` | `[0.0, 0.0, 0.0]` | Perceived 3D world position of the grasp target centroid (m). |
| `object_half_size` | `list[float]` | `[0.025, 0.025, 0.025]` | Approximate object half-extents `[dx, dy, dz]` (m). |
| `max_steps` | `int` | `45` | Maximum SAC control iterations. |
| `effort_threshold` | `float` | `18.0` | Total finger torque threshold for force-balanced grasp detection. |
| `arm_id` | `int` | `0` | `0` = right hand (`gripper0`), `1` = left hand (`gripper1`, zero-shot mirror). |
| `min_effort_n` | `float` | `12.0` | Minimum total finger effort to return `"grasped"`. |
| `apply_preshape` | `bool` | `False` | If `True`, move fingers to canonical Active-force preshape before closing. |

## Outputs

| Name | Type | Description |
|---|---|---|
| `route` | `str` | `"grasped"` or `"not_grasped"`. |
| `grasp_steps` | `int` | Number of SAC control iterations executed. |
| `total_finger_effort` | `float` | Sum of absolute measured finger joint torques at completion. |
| `final_finger_q` | `list[float]` | Final 20-DOF finger joint angles (rad). |
