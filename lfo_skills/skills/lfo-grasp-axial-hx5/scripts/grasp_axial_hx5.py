"""LfO Axial Multi-Finger Grasp Skill (`lfo-grasp-axial-hx5`):
Executes a 20-DOF flat-finger axial vise grasp (works identically on right and
mirrored left Robotis HX5-D20 hands) with finger-effort handshake verification.
"""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    route: str
    total_finger_effort: float
    final_finger_q: list[float]


def run(
    ctx: NodeContext,
    arm_id: int = 1,
    mode: str = "grasp",
    q_mcp: float = 0.64,
    q_pip: float = 0.38,
    q_dip: float = 0.24,
    q_t2: float = 0.76,
    q_t3: float = 0.52,
    steps: int = 25,
    min_effort_n: float = 5.0,
) -> Output:
    """Close (or incrementally lock) the HX5-D20 hand in an axial vise grasp."""
    aid = int(arm_id)
    akw = {"arm_id": aid} if aid != 0 else {}
    state: dict[str, Any] = ctx.tool("robot.get_hand_state", **akw)
    q_start = np.asarray(state["finger_qpos"], dtype=np.float64).copy()
    if len(q_start) != 20:
        q_start = np.zeros(20, dtype=np.float64)

    n_steps = max(1, int(steps))
    total_effort = 0.0
    q_cmd = q_start.copy()

    if str(mode).lower() == "lock":
        q_end = q_start.copy()
        q_end[2] = min(0.92, q_end[2] + 0.14)
        q_end[3] = min(0.72, q_end[3] + 0.12)
        for f in range(1, 5):
            q_end[f * 4 + 1] = min(0.86, q_end[f * 4 + 1] + 0.16)
            q_end[f * 4 + 2] = min(0.56, q_end[f * 4 + 2] + 0.12)
            q_end[f * 4 + 3] = min(0.40, q_end[f * 4 + 3] + 0.10)
        for k in range(1, n_steps + 1):
            a = k / float(n_steps)
            q_cmd = (1.0 - a) * q_start + a * q_end
            res = ctx.tool("robot.set_hand_qpos", finger_qpos=q_cmd.tolist(), sub_steps=1, **akw)
            total_effort = float(res.get("total_finger_effort", total_effort))
    else:
        for k in range(1, n_steps + 1):
            a = k / float(n_steps)
            q_cmd[0] = 0.175
            q_cmd[1] = -1.745
            q_cmd[2] = -0.15 + a * (float(q_t2) + 0.15)
            q_cmd[3] = -0.15 + a * (float(q_t3) + 0.15)
            for f in range(1, 5):
                q_cmd[f * 4 + 1] = a * float(q_mcp)
                q_cmd[f * 4 + 2] = a * float(q_pip)
                q_cmd[f * 4 + 3] = a * float(q_dip)
            res = ctx.tool("robot.set_hand_qpos", finger_qpos=q_cmd.tolist(), sub_steps=2, **akw)
            total_effort = float(res.get("total_finger_effort", total_effort))

    route = "grasped" if total_effort >= float(min_effort_n) else "failed"
    return {
        "route": route,
        "total_finger_effort": float(total_effort),
        "final_finger_q": [float(v) for v in q_cmd],
    }
