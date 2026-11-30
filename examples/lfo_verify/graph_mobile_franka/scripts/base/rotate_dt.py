"""LfO mobile platform skill: rotate platform by ``dt_deg`` degrees (+ right / - left)."""

from __future__ import annotations

from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: str
    base_pose_after: dict[str, Any]
    rotated_dt_deg: float


def run(ctx: NodeContext, dt_deg: float = 0.0) -> Output:
    """Rotate mobile platform by ``dt_deg`` degrees (+ = right/CW, - = left/CCW)."""
    before = ctx.tool("base.get_pose")
    res = ctx.tool("base.move_delta", dx=0.0, dy=0.0, dz=0.0, dtheta_deg=float(dt_deg))
    after = ctx.tool("base.get_pose")
    status = res.get("status") if isinstance(res, dict) else "completed"
    # Sign convention: +dt_deg is clockwise (right), which is -yaw in standard right-handed Z-up
    delta_right_deg = -(float(after["yaw_deg"]) - float(before["yaw_deg"]))
    if status in ("failed", "blocked", "cancelled", "unreachable"):
        return {"route": "failed", "base_pose_after": after["pose"], "rotated_dt_deg": delta_right_deg}
    return {"route": "rotated", "base_pose_after": after["pose"], "rotated_dt_deg": delta_right_deg}
