"""LfO mobile platform skill: translate along Y by ``dy_m`` meters."""

from __future__ import annotations

from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: str
    base_pose_after: dict[str, Any]
    moved_dy_m: float


def run(ctx: NodeContext, dy_m: float = 0.0, arm_id: int = 0) -> Output:
    """Move mobile platform ``arm_id`` by ``dy_m`` meters along Y."""
    akw = {"arm_id": int(arm_id)} if int(arm_id) != 0 else {}
    before = ctx.tool("base.get_pose", **akw)
    res = ctx.tool("base.move_delta", dx=0.0, dy=float(dy_m), dz=0.0, dtheta_deg=0.0, **akw)
    after = ctx.tool("base.get_pose", **akw)
    status = res.get("status") if isinstance(res, dict) else "completed"
    moved = float(after["y"]) - float(before["y"])
    if status in ("failed", "blocked", "cancelled", "unreachable"):
        return {"route": "failed", "base_pose_after": after["pose"], "moved_dy_m": moved}
    return {"route": "arrived", "base_pose_after": after["pose"], "moved_dy_m": moved}
