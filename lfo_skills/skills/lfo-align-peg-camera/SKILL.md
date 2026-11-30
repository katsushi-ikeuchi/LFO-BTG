---
name: lfo-align-peg-camera
description: >
  Aligns a grasped prismatic peg to a target holed box (supporting arbitrary
  box XY shift and yaw rotation) via zero-oracle orthogonal RGB-D visual
  servoing with two-stage SVD and flat-face plane fitting. Use when a held peg
  must be aligned vertically and rotationally to a tight-clearance hole before
  force-guided insertion.
gap:
  exit_conditions:
    aligned: Held peg aligned vertically and rotationally to the target hole within tolerance.
    failed: Camera observation unavailable or alignment error.
---

# lfo-align-peg-camera

Zero-oracle visual servoing skill for aligning a held prismatic peg to a target
hole entrance prior to force-guided insertion (`lfo-insert-nc-pr`).

## Algorithm Overview

1. **Point-Cloud Extraction**: Back-projects the held peg (blue color mask,
   lower unoccluded segment below fingers) and target box side walls from two
   orthogonal RGB-D cameras (`front_camera` along `-X`, `side_camera` along `-Y`).
2. **Two-Stage Pose Estimation**:
   - **Stage A (Coarse, `tilt >= 8 deg` or `|yaw| >= 12 deg`)**: 6-slice
     midpoint SVD for 3D peg axis + 2D tight bounding-box yaw fit (`[-45, +45]` deg).
   - **Stage B (Fine, `tilt < 8 deg` and `|yaw| < 20 deg`)**: Two-pass inlier
     least-squares flat-face plane fitting on `+X` and `+Y` faces of both the
     peg and the target box, yielding `box_yaw`, `peg_yaw`, and exact size-free
     centers via $\mathbf{c} = \mathbf{M}_{+X} + \mathbf{M}_{+Y} - \mathbf{P}_{\text{corner}}$.
3. **Hybrid Closed-Loop Visual Servoing**:
   - Drives `tilt -> 0 deg` and relative yaw `((peg_yaw - box_yaw + 45) % 90) - 45 -> 0 deg`
     using damped integral wrist orientation control (`robot.movel`).
   - Optionally delegates fine X alignment to the mobile base (`base.move_delta`)
     to avoid vertical-wrist arm X joint limits while keeping orientation undisturbed.

## Inputs

| Name | Type | Default | Description |
|---|---|---|---|
| `perceived_hole_top` | `list[float]` | required | Coarse `[hx, hy, box_top_z]` of target hole top from overhead RGB-D (m). |
| `peg_half_size` | `list[float]` | `[0.0225, 0.0225, 0.120]` | Peg half-extents `[hx, hy, hz]` (m). |
| `front_camera` | `str` | `"left_front"` | Camera observing the `+X` faces (looking along `-X`). |
| `side_camera` | `str` | `"left_side"` | Camera observing the `+Y` faces (looking along `-Y`). |
| `max_iterations` | `int` | `12` | Maximum closed-loop visual servo iterations. |
| `hover_clearance_m` | `float` | `0.007` | Target tip clearance above `box_top_z` at alignment completion (m). |
| `use_mobile_base_x` | `bool` | `true` | If true, use `base.move_delta(dx=...)` for X fine trim; otherwise use arm wrist. |
| `snapshot_dir` | `str` | `""` | Optional directory to save before/after RGB snapshots. |

## Outputs

| Name | Type | Description |
|---|---|---|
| `route` | `str` | `"aligned"` on successful alignment. |
| `hole_entry_pose` | `Se3Pose` | Converged EE pose anchored directly above the hole entrance for `lfo-insert-nc-pr`. |
| `final_tilt_deg` | `float` | Final camera-measured 3D peg tilt from vertical (deg). |
| `final_yaw_deg` | `float` | Final camera-measured relative yaw `peg_yaw - box_yaw` (deg). |
| `estimated_box_yaw_deg` | `float` | Camera-measured target box yaw (deg, mod 90). |
| `estimated_tip_pos` | `list[float]` | Final estimated peg bottom-tip `[x, y, z]` in world frame (m). |
