from typing import TypedDict

from gap import NodeContext
from gap_core.types import Se3Pose


class Output(TypedDict):
    ee_pose_before: Se3Pose


def run(ctx: NodeContext, arms: list) -> Output:
    if not arms:
        raise RuntimeError("no arm states in observation; cannot determine which arm holds the sponge")

    # Heuristic: the arm currently holding an object has its gripper closed,
    # i.e. the lowest gripper_fraction among all arms in the observation.
    holding_arm = min(arms, key=lambda a: a["gripper_fraction"])

    return {"ee_pose_before": holding_arm["ee_pose"]}