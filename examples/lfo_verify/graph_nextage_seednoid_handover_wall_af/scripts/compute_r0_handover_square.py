"""Square right arm (arm_id=0) into nominal horizontal handover pose after base_yaw_handover."""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation as R


class Output(TypedDict):
    route: str
    r0_handover_pose: dict[str, Any]


def run(ctx: NodeContext, handover_unyaw_deg: float = 0.0, arm_id: int = 0) -> Output:
    ee0 = ctx.tool("robot.get_ee_pose", arm_id=int(arm_id))["pose"]
    if abs(float(handover_unyaw_deg)) < 0.1:
        return {"route": "skip", "r0_handover_pose": ee0}
    b = ctx.tool("base.get_pose", arm_id=int(arm_id))
    th = np.radians(19.0)
    ry = np.array([[np.cos(th), 0.0, np.sin(th)], [0.0, 1.0, 0.0], [-np.sin(th), 0.0, np.cos(th)]], dtype=np.float64)
    r0_mat = ry @ np.diag([-1.0, 1.0, -1.0])
    q = R.from_matrix(r0_mat).as_quat()  # xyzw
    pose = {
        "position": {
            "x": float(b["x"]) + 0.50,
            "y": float(b["y"]) - 0.42,
            "z": 0.916,
        },
        "rotation": {"w": float(q[3]), "x": float(q[0]), "y": float(q[1]), "z": float(q[2])},
    }
    print(f"[compute_r0_handover_square] squaring r0 to ({pose['position']['x']:+.3f}, {pose['position']['y']:+.3f}, {pose['position']['z']:.3f})")
    return {"route": "square", "r0_handover_pose": pose}
