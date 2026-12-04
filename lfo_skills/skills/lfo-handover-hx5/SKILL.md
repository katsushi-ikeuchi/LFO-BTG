---
name: lfo-handover-hx5
description: >
  Performs zero-oracle bimanual bar handover dynamically anchored to the giver
  arm's current end-effector pose using onboard RGB-D perception and the
  trained SAC multi-finger grasp controller (lfo-grasp-hx5). Use when handing
  over a held bar from one HX5-D20 hand to another at the giver hand's current
  position.
gap:
  exit_conditions:
    handed_over: Receiver verified grasp via SAC finger-effort handshake and giver released and retracted.
    not_detected: Protruding bar end could not be localized from onboard RGB-D cameras.
    not_grasped: Receiver SAC grasp effort remained below min_effort_n; giver kept holding safely.
    failed: Tool or execution error during bimanual handover.
---

# lfo-handover-hx5

Encapsulates bimanual handover as a single embodiment-agnostic GaP skill.
Instead of pre-computing absolute handover coordinates, the skill queries
`robot.get_ee_pose(arm_id=giver_arm_id)` at invocation time and performs the
entire handover dynamically relative to wherever the giver arm is holding the
object.

## Inputs

| Name | Type | Default | Description |
|---|---|---|---|
| `giver_arm_id` | `int` | `0` | Arm index currently holding the bar (anchor hand). |
| `receiver_arm_id` | `int` | `1` | Arm index receiving the bar. |
| `peg_half_size` | `Vec3` | `[0.0225, 0.0225, 0.120]` | Perceived bar half-extents (m). |
| `peg_length_m` | `float` | `0.360` | Bar length (m) for dynamic wrist-cam standoff & lift sizing. |
| `receiver_wrist_camera` | `str` | `"gripper1_gripper_cam"` | Primary onboard wrist RGB-D camera on receiver. |
| `fallback_camera` | `str` | `"head_cam"` | Fallback onboard RGB-D camera (e.g., `head_cam`). |
| `left_hand_mirrored` | `bool` | `true` | Whether receiver hand uses mirrored left HX5-D20 geometry. |
| `min_effort_n` | `float` | `5.0` | Minimum verified finger effort before giver releases. |
| `giver_retract_lift_m` | `float` | `0.18` | Upward retraction distance for giver arm after release. |

## Outputs

| Name | Type | Description |
|---|---|---|
| `route` | `str` | `"handed_over"`, `"not_detected"`, `"not_grasped"`, or `"failed"`. |
| `grasp_point` | `Vec3` | Localized 3D grasp point on the bar end (m). |
| `total_finger_effort` | `float` | Verified SAC grasp effort on receiver hand. |
| `lift_dz_m` | `float` | Recommended post-handover vertical lift clearance (m). |
| `used_camera` | `str` | Camera that localized the bar end. |
