"""LfO mobile platform skill: elevate/lower platform along Z by ``dz_m`` meters."""

from __future__ import annotations

from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: str
    base_pose_after: dict[str, Any]
    moved_dz_m: float


def run(ctx: NodeContext, dz_m: float = 0.0, arm_id: int = 0) -> Output:
    """Change mobile platform ``arm_id`` height by ``dz_m`` meters along Z."""
    akw = {"arm_id": int(arm_id)} if int(arm_id) != 0 else {}
    before = ctx.tool("base.get_pose", **akw)
    res = ctx.tool("base.move_delta", dx=0.0, dy=0.0, dz=float(dz_m), dtheta_deg=0.0, **akw)
    after = ctx.tool("base.get_pose", **akw)
    status = res.get("status") if isinstance(res, dict) else "completed"
    moved = float(after["z"]) - float(before["z"])
    if status in ("failed", "blocked", "cancelled", "unreachable"):
        return {"route": "failed", "base_pose_after": after["pose"], "moved_dz_m": moved}
    return {"route": "arrived", "base_pose_after": after["pose"], "moved_dz_m": moved}
