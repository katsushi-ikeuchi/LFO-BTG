"""Move arm to a low start pose (TCP frame) and compute a transport target pose."""

from __future__ import annotations

from typing import TypedDict

from gap import NodeContext
from gap_core.types import Se3Pose


class Output(TypedDict):
    ee_pose_at_grasp: Se3Pose
    target_pose: Se3Pose


def run(ctx: NodeContext) -> Output:
    ee0: Se3Pose = ctx.tool("robot.get_ee_pose", arm_id=0)["pose"]
    p0 = ee0["position"]
    r0 = dict(ee0["rotation"])

    # ee0 is panda_hand link (~0.10m above fingertip TCP when pointing down).
    # Move fingertip TCP to z = p0.z - 0.18 (i.e. hand at p0.z - 0.08).
    grasp_tcp: Se3Pose = {
        "position": {"x": float(p0["x"]), "y": float(p0["y"]), "z": float(p0["z"]) - 0.18},
        "rotation": r0,
    }
    ctx.tool("robot.go_to_pose_cartesian", pose=grasp_tcp, arm_id=0)

    # After lfo-pick-pc-nc lifts +0.08m in Z, transport +0.08m in Y in TCP frame.
    target_pose: Se3Pose = {
        "position": {
            "x": float(grasp_tcp["position"]["x"]),
            "y": float(grasp_tcp["position"]["y"]) + 0.08,
            "z": float(grasp_tcp["position"]["z"]) + 0.08,
        },
        "rotation": dict(r0),
    }
    return {"ee_pose_at_grasp": grasp_tcp, "target_pose": target_pose}
