"""LfO mobile platform skill: elevate/lower platform along Z by ``dz_m`` meters."""

from __future__ import annotations

from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: str
    base_pose_after: dict[str, Any]
    moved_dz_m: float


def run(ctx: NodeContext, dz_m: float = 0.0) -> Output:
    """Change mobile platform height by ``dz_m`` meters along Z."""
    before = ctx.tool("base.get_pose")
    res = ctx.tool("base.move_delta", dx=0.0, dy=0.0, dz=float(dz_m), dtheta_deg=0.0)
    after = ctx.tool("base.get_pose")
    status = res.get("status") if isinstance(res, dict) else "completed"
    moved = float(after["z"]) - float(before["z"])
    if status in ("failed", "blocked", "cancelled", "unreachable"):
        return {"route": "failed", "base_pose_after": after["pose"], "moved_dz_m": moved}
    return {"route": "arrived", "base_pose_after": after["pose"], "moved_dz_m": moved}
