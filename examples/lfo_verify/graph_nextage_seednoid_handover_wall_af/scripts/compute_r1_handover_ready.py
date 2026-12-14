"""Undo left-arm wall tuck before bimanual_handover so robot1 returns to its exact nominal pose."""

from __future__ import annotations

from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    r1_handover_ready_pose: dict[str, Any]


def run(
    ctx: NodeContext,
    r1_tuck_dx_m: float = 0.0,
    r1_tuck_dy_m: float = 0.0,
    r1_tuck_dz_m: float = 0.0,
    arm_id: int = 1,
) -> Output:
    ee1 = ctx.tool("robot.get_ee_pose", arm_id=int(arm_id))["pose"]
    p1 = ee1["position"]
    return {
        "r1_handover_ready_pose": {
            "position": {
                "x": float(p1["x"]) - float(r1_tuck_dx_m),
                "y": float(p1["y"]) - float(r1_tuck_dy_m),
                "z": float(p1["z"]) - float(r1_tuck_dz_m),
            },
            "rotation": ee1["rotation"],
        }
    }
