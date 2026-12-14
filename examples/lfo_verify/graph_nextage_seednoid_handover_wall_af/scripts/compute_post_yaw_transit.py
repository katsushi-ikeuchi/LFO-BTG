"""Compute exact Left Desk base transit (dx, dy, dz) from live post-yaw EE1 pose."""

from __future__ import annotations

from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    r1_transit_dx_m: float
    r1_transit_dy_m: float
    r1_transit_dz_m: float
    r1_above_hole_pose: dict[str, Any]


def run(
    ctx: NodeContext,
    perceived_hole_top: list[float],
    peg_length_m: float = 0.360,
    arm_id: int = 1,
) -> Output:
    hx, hy, box_top_z = (float(v) for v in perceived_hole_top)
    aid = int(arm_id)
    ee1 = ctx.tool("robot.get_ee_pose", arm_id=aid)["pose"]
    b = ctx.tool("base.get_pose", arm_id=aid)
    cur_x = float(ee1["position"]["x"])
    cur_y = float(ee1["position"]["y"])
    cur_z = float(ee1["position"]["z"])

    target_ee_x = hx + 0.016
    target_ee_y = hy + 0.133
    target_ee_z = box_top_z + float(peg_length_m) + 0.02

    dx_base = target_ee_x - cur_x
    if float(b["x"]) + dx_base > hx - 0.56:
        dx_base = (hx - 0.56) - float(b["x"])
    dy_base = target_ee_y - cur_y
    dz_base = target_ee_z - cur_z

    above_hole_pose = {
        "position": {"x": float(target_ee_x), "y": float(target_ee_y), "z": float(target_ee_z)},
        "rotation": ee1["rotation"],
    }
    print(
        f"[compute_post_yaw_transit] cur_ee=({cur_x:+.3f},{cur_y:+.3f},{cur_z:.3f}) -> "
        f"dxyz=({dx_base:+.3f},{dy_base:+.3f},{dz_base:+.3f})"
    )
    return {
        "r1_transit_dx_m": float(dx_base),
        "r1_transit_dy_m": float(dy_base),
        "r1_transit_dz_m": float(dz_base),
        "r1_above_hole_pose": above_hole_pose,
    }
