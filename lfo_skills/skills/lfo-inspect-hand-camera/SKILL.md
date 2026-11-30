---
name: lfo-inspect-hand-camera
description: >
  Bimanual hand-camera observation skill: positions the camera-bearing arm
  (default right arm, `arm_id=0`, `camera_hand_right`) at a standoff vantage
  pose facing a target world pose (e.g. a bolt held by the left hand, or a
  mating hole feature for B4/B9 visual alignment), captures a distorted RGB-D
  frame, and returns the camera pose and saved image path. Use when one arm
  must visually inspect or photograph what the other arm is holding or
  assembling.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: perception
  tags: [lfo, bimanual, perception, camera, hand-camera, ur5e-duct]
gap:
  requires:
    connector: [robot.get_tcp_pose, robot.movel, robot.start_camera_streams, robot.get_images, robot.stop_camera_streams]
  exit_conditions:
    captured: Hand camera moved to vantage pose and captured a valid RGB-D frame; `camera_pose` and `image_path` bound.
    failed: Vantage pose unreachable or camera capture failed.
  required_inputs:
    ee_pose_at_grasp: Se3Pose
  produces_outputs:
    camera_pose: Se3Pose
    image_path: string
  canonical_scripts:
    - capture_hand_view: scripts/capture_hand_view.py
  streaming: false
---

# lfo-inspect-hand-camera

Positions a camera-equipped arm (default `arm_id=0`, `camera_hand_right` on the
dual-arm UR5e+Duct rig) to look at a target 3D pose — such as a bolt held by
the left arm (`arm_id=1`) or a mating hole feature needed by `lfo-insert-nc-pr`
(B4/B9 visual feedback) — and captures an RGB-D image.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `camera_arm_id` | `0` (`right`) | Arm carrying the wrist RGB-D camera |
| `camera_name` | `"camera_hand_right"` | Public camera name in `devices.py` |
| `standoff_m` | `0.25` | Distance from `target_pose` along view offset |
| `output_path` | `"run/hand_camera_capture.png"` | File path to save the captured RGB image |

## Recommended Subgraph State Flow

```text
capture_hand_view ──captured──▶ (done or downstream perception/insertion)
         └──failed──▶ abort
```
