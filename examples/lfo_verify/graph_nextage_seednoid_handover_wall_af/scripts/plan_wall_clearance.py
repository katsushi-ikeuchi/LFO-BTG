"""Plan dynamic wall-clearance lift or lateral detour from perceived wall geometry."""

from __future__ import annotations

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: str
    wall_lift_dz_m: float
    detour_dx_m: float


def run(
    ctx: NodeContext,
    wall_top_z_m: float,
    wall_x_min_m: float,
    arm_id: int = 1,
    peg_length_m: float = 0.360,
    safety_margin_m: float = 0.120,
    default_lift_dz_m: float = 0.160,
    max_reachable_ee_z_m: float = 1.420,
) -> Output:
    ee1 = ctx.tool("robot.get_ee_pose", arm_id=int(arm_id))["pose"]
    cur_ee_x = float(ee1["position"]["x"])
    cur_ee_z = float(ee1["position"]["z"])

    required_ee_z = max(
        cur_ee_z + float(default_lift_dz_m),
        float(wall_top_z_m) + float(peg_length_m) + float(safety_margin_m),
    )
    if required_ee_z <= float(max_reachable_ee_z_m):
        route = "clear_over"
        wall_lift_dz = max(float(default_lift_dz_m), required_ee_z - cur_ee_z)
        detour_dx = 0.0
    else:
        route = "detour_x"
        wall_lift_dz = float(default_lift_dz_m)
        # Pull mobile base back along -X only if the held peg is not already >=14 cm behind wall_x_min
        detour_dx = min(0.0, (float(wall_x_min_m) - 0.14) - cur_ee_x)

    print(
        f"[plan_wall_clearance] wall_top_z={float(wall_top_z_m):.4f}m, cur_ee_z={cur_ee_z:.3f}m -> "
        f"route={route}, target_ee_z={cur_ee_z + wall_lift_dz:.3f}m, wall_lift_dz={wall_lift_dz:+.3f}m, detour_dx={detour_dx:+.3f}m"
    )
    return {
        "route": route,
        "wall_lift_dz_m": float(wall_lift_dz),
        "detour_dx_m": float(detour_dx),
    }
