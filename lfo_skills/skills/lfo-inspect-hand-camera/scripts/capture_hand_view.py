"""Bimanual hand-camera observation skill script.

Moves ``camera_arm_id`` (default 0=right, carrying ``camera_hand_right``) to a
standoff vantage pose looking toward ``target_pose``, captures an RGB-D frame,
and saves the RGB image to ``output_path``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    route: str
    camera_pose: dict[str, Any]
    image_path: str


def _pose_list_to_se3(pose: list[float]) -> dict[str, list[float]]:
    return {
        "position": [float(pose[0]), float(pose[1]), float(pose[2])],
        "rotation": [float(pose[3]), float(pose[4]), float(pose[5]), float(pose[6])],
    }


def run(
    ctx: NodeContext,
    ee_pose_at_grasp: dict[str, Any],
    camera_arm_id: int = 0,
    camera_name: str = "camera_hand_right",
    standoff_m: float = 0.25,
    output_path: str = "run/hand_camera_capture.png",
) -> Output:
    """Position the hand-camera arm above/beside ``ee_pose_at_grasp`` and capture RGB-D."""
    current = list(ctx.tool("robot.get_tcp_pose", arm_id=int(camera_arm_id), origin_link_name="world"))
    target_pos = np.asarray(ee_pose_at_grasp["position"], dtype=float)

    # Vantage point offset above the target while keeping current wrist orientation
    vantage = list(current)
    vantage[0] = float(target_pos[0])
    vantage[1] = float(target_pos[1])
    vantage[2] = float(target_pos[2] + float(standoff_m))

    move_res = ctx.tool(
        "robot.movel",
        pose=vantage,
        arm_id=int(camera_arm_id),
        velocity=0.08,
        origin_link_name="world",
    )
    if isinstance(move_res, dict) and move_res.get("status") in ("cancelled", "unreachable", "timeout"):
        ctx.tool("robot.stop_arm", arm_id=int(camera_arm_id))
        return {"route": "failed", "camera_pose": _pose_list_to_se3(current), "image_path": ""}

    try:
        ctx.tool("robot.start_camera_streams")
        frame = ctx.tool("robot.get_images", camera_name=str(camera_name))
        cam_pose = ctx.tool("robot.get_camera_pose", camera_name=str(camera_name))
    finally:
        ctx.tool("robot.stop_camera_streams")

    saved_path = str(output_path)
    if isinstance(frame, dict) and "images" in frame and "rgb" in frame["images"]:
        import imageio.v3 as iio

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(out, frame["images"]["rgb"])
        saved_path = str(out)

    if isinstance(cam_pose, dict) and "position" in cam_pose and "rotation" in cam_pose:
        se3_cam = cam_pose
    else:
        after = list(ctx.tool("robot.get_tcp_pose", arm_id=int(camera_arm_id), origin_link_name="world"))
        se3_cam = _pose_list_to_se3(after)

    return {
        "route": "captured",
        "camera_pose": se3_cam,
        "image_path": saved_path,
    }
