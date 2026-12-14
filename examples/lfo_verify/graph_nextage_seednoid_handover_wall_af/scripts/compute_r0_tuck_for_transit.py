"""Tuck right arm (arm_id=0) inward behind the tall wall before transiting forward on Left Desk side."""

from __future__ import annotations

from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: str
    r0_tuck_pose: dict[str, Any]


def run(ctx: NodeContext, insert_yaw_deg: float = 0.0, arm_id: int = 0) -> Output:
    ee0 = ctx.tool("robot.get_ee_pose", arm_id=int(arm_id))["pose"]
    if abs(float(insert_yaw_deg)) < 1.0:
        return {"route": "skip", "r0_tuck_pose": ee0}
    b = ctx.tool("base.get_pose", arm_id=int(arm_id))
    # Tuck right hand inward & slightly back so it stays >=20 cm clear on the +Y side of the 120 cm wall
    # during base_transit_dx (instead of hanging out at y_local=-0.42 into the wall!).
    pose = {
        "position": {
            "x": float(b["x"]) + 0.36,
            "y": float(b["y"]) - 0.16,
            "z": float(ee0["position"]["z"]),
        },
        "rotation": ee0["rotation"],
    }
    print(f"[compute_r0_tuck_for_transit] tucking r0 to ({pose['position']['x']:+.3f}, {pose['position']['y']:+.3f}, {pose['position']['z']:.3f})")
    return {"route": "tuck", "r0_tuck_pose": pose}

