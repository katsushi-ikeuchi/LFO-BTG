"""Lower into the basket, release the grasped object, and retract home."""

from __future__ import annotations

from typing import TypedDict

from gap import NodeContext
from gap_core.types import Se3Pose


class Output(TypedDict):
    released: bool


def run(ctx: NodeContext, drop_pose: Se3Pose) -> Output:
    ctx.tool("robot.go_to_pose_cartesian", pose=drop_pose, arm_id=0)
    ctx.tool("robot.open_gripper", settle_steps=40, arm_id=0)
    ctx.tool("robot.go_home")
    return {"released": True}
