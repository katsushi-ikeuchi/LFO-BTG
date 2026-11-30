"""LfO mobile platform skill: translate along Y by ``dy_m`` meters."""

from __future__ import annotations

from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: str
    base_pose_after: dict[str, Any]
    moved_dy_m: float


def run(ctx: NodeContext, dy_m: float = 0.0) -> Output:
    """Move mobile platform by ``dy_m`` meters along Y."""
    before = ctx.tool("base.get_pose")
    res = ctx.tool("base.move_delta", dx=0.0, dy=float(dy_m), dz=0.0, dtheta_deg=0.0)
    after = ctx.tool("base.get_pose")
    status = res.get("status") if isinstance(res, dict) else "completed"
    moved = float(after["y"]) - float(before["y"])
    if status in ("failed", "blocked", "cancelled", "unreachable"):
        return {"route": "failed", "base_pose_after": after["pose"], "moved_dy_m": moved}
    return {"route": "arrived", "base_pose_after": after["pose"], "moved_dy_m": moved}
