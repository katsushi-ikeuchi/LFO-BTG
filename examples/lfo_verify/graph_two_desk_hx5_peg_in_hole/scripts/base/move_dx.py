"""LfO mobile platform skill: translate along X by ``dx_m`` meters."""

from __future__ import annotations

from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: str
    base_pose_after: dict[str, Any]
    moved_dx_m: float


def run(ctx: NodeContext, dx_m: float = 0.0) -> Output:
    """Move mobile platform by ``dx_m`` meters along X."""
    before = ctx.tool("base.get_pose")
    res = ctx.tool("base.move_delta", dx=float(dx_m), dy=0.0, dz=0.0, dtheta_deg=0.0)
    after = ctx.tool("base.get_pose")
    status = res.get("status") if isinstance(res, dict) else "completed"
    moved = float(after["x"]) - float(before["x"])
    if status in ("failed", "blocked", "cancelled", "unreachable"):
        return {"route": "failed", "base_pose_after": after["pose"], "moved_dx_m": moved}
    return {"route": "arrived", "base_pose_after": after["pose"], "moved_dx_m": moved}
