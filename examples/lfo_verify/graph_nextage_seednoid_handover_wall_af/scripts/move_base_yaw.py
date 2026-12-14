"""Smoothly rotate the 4-DOF mobile base in yaw (dyaw_deg) when avoiding a tall wall."""

from __future__ import annotations

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: str
    yaw_deg: float


def run(ctx: NodeContext, dyaw_deg: float = 0.0, dx_m: float = 0.0, dy_m: float = 0.0, arm_id: int = 0) -> Output:
    if abs(float(dyaw_deg)) >= 0.1 or abs(float(dx_m)) >= 1e-4 or abs(float(dy_m)) >= 1e-4:
        res = ctx.tool(
            "base.move_delta",
            dx=float(dx_m),
            dy=float(dy_m),
            dz=0.0,
            dyaw_deg=float(dyaw_deg),
            arm_id=int(arm_id),
        )
        yaw = float(res.get("yaw_deg", 0.0))
        print(f"[move_base_yaw] dyaw={float(dyaw_deg):+.1f} deg, dxy=({float(dx_m):+.3f},{float(dy_m):+.3f}) -> yaw={yaw:+.1f} deg")
    else:
        b = ctx.tool("base.get_pose", arm_id=int(arm_id))
        yaw = float(b.get("yaw_deg", 0.0))
    return {"route": "arrived", "yaw_deg": yaw}

