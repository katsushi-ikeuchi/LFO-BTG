"""Close gripper and lower near table surface before lfo-place-nc-pc."""

from __future__ import annotations

from typing import TypedDict

from gap import NodeContext
from gap_core.types import Se3Pose


class Output(TypedDict):
    ee_pose_before: Se3Pose


def run(ctx: NodeContext) -> Output:
    ctx.tool("robot.close_gripper", settle_steps=20, arm_id=0)
    for _ in range(35):
        ctx.tool("sim.apply_policy_action", action=[0.0, 0.0, -0.25, 0.0, 0.0, 0.0, 1.0])
    ee = ctx.tool("robot.get_ee_pose", arm_id=0)["pose"]
    return {"ee_pose_before": ee}
