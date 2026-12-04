---
name: lfo-perceive-end-wrist-cam
description: >
  Perceives a held bar's free end in world coordinates using zero-oracle RGB-D
  from a wrist-mounted hand camera (e.g. gripper1_gripper_cam), with optional
  overhead fallback. Use when localizing the free end of a held object before
  axial handover grasping.
gap:
  exit_conditions:
    detected: Held object free end localized in world coordinates.
    not_detected: Insufficient object points detected in wrist and fallback cameras.
    failed: Tool unavailable or execution error.
---

# lfo-perceive-end-wrist-cam

Backprojects RGB-D pixels from a wrist-mounted camera to localize the free end
(`+Y` end by default) of a held object for axial handover grasping.

## Inputs

| Name | Type | Default | Description |
|---|---|---|---|
| `camera_name` | `str` | `"gripper1_gripper_cam"` | Wrist RGB-D camera name in `robot.get_observation`. |
| `fallback_camera` | `str` | `"wide_top"` | Overhead fallback camera if wrist view has too few points. |
| `z_min_m` | `float` | `0.62` | Minimum world Z filter for held object points (m). |
| `z_max_m` | `float` | `1.10` | Maximum world Z filter for held object points (m). |
| `end_grasp_depth_m` | `float` | `0.060` | Inward offset from the detected free end for axial grasping (m). |
| `snapshot_path` | `str` | `""` | Optional PNG path to save the wrist camera view. |

## Outputs

| Name | Type | Description |
|---|---|---|
| `route` | `str` | `"detected"` or `"failed"`. |
| `end_pos` | `list[float]` | Detected `[cx, y_end, cz]` of the free end in world coordinates (m). |
| `grasp_point` | `list[float]` | Recommended axial grasp point `[gx, gy, gz]` inward from the free end (m). |
| `num_pts` | `int` | Number of valid 3D object points backprojected. |
| `used_camera` | `str` | Camera name actually used for detection. |
