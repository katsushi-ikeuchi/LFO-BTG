"""Compute a free-space bring target pose above the destination container OBB."""

from __future__ import annotations

from typing import TypedDict

from gap import NodeContext
from gap_core.types import OrientedBoundingBox, Se3Pose


class Output(TypedDict):
    target_pose: Se3Pose
    drop_pose: Se3Pose


def run(
    ctx: NodeContext,
    container_obb: OrientedBoundingBox,
    ee_pose_after_pick: Se3Pose,
) -> Output:
    del ctx
    c = container_obb["center"]
    ext = container_obb["extent"]
    rim_z = float(c["z"]) + float(ext["z"])
    carry_z = max(float(ee_pose_after_pick["position"]["z"]), rim_z + 0.14)
    rot = dict(ee_pose_after_pick["rotation"])

    target_pose: Se3Pose = {
        "position": {"x": float(c["x"]), "y": float(c["y"]), "z": carry_z},
        "rotation": rot,
    }
    drop_pose: Se3Pose = {
        "position": {"x": float(c["x"]), "y": float(c["y"]), "z": rim_z + 0.04},
        "rotation": rot,
    }
    return {"target_pose": target_pose, "drop_pose": drop_pose}
