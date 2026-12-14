"""Compute the current 3D world position of the peg grasped inside `arm_id`'s hand
after vertical reorientation, so `lfo-grasp-active-force-hx5` receives the exact
current palm-local target instead of the stale pre-rotation handover coordinate.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation as R


class Output(TypedDict):
    current_peg_pos: list[float]


def run(ctx: NodeContext, arm_id: int = 1, left_hand_mirrored: bool = True) -> Output:
    tcp = ctx.tool("robot.get_tcp_pose", arm_id=int(arm_id))
    p_ee = np.asarray(tcp[:3], dtype=np.float64)
    q_wxyz = [float(v) for v in tcp[3:7]]
    rot = R.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_matrix()
    mid_y = -0.0161 if bool(left_hand_mirrored) else +0.0161
    mid_local = np.array([-0.1261, mid_y, -0.0428], dtype=np.float64)
    peg_world = p_ee + rot @ mid_local
    return {"current_peg_pos": [float(v) for v in peg_world]}
