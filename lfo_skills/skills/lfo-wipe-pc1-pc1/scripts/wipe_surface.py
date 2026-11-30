"""LfO PC1-PC1 (STG2, Wipe) skill script.

Slides a held object across a contact surface along ``wipe_dir`` (S) while
maintaining normal contact force around ``target_force_n`` along
``surface_normal`` (U) (A1 + B1 + B2):
    if f_u > delta_col OR f_u < delta_zero: adjust()
    if s == goal_s AND t == goal_t: stop()
"""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    route: str
    ee_pose_after: dict[str, Any]
    mean_normal_force_n: float


def _has_tool(ctx: NodeContext, name: str) -> bool:
    reg = getattr(ctx, "_tool_registry", None)
    return reg is not None and name in reg


def _se3_to_pose_list(se3: dict[str, Any]) -> list[float]:
    pos = se3["position"]
    rot = se3["rotation"]
    if isinstance(pos, dict):
        px, py, pz = float(pos["x"]), float(pos["y"]), float(pos["z"])
    else:
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    if isinstance(rot, dict):
        rw, rx, ry, rz = float(rot["w"]), float(rot["x"]), float(rot["y"]), float(rot["z"])
    else:
        rw, rx, ry, rz = float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3])
    return [px, py, pz, rw, rx, ry, rz]


def _quat_rotate_wxyz(q: list[float], v: tuple[float, float, float]) -> tuple[float, float, float]:
    w, x, y, z = q
    vx, vy, vz = v
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def _get_current_pose_list(ctx: NodeContext, arm_id: int, ee_to_tcp_z: float = 0.10) -> list[float]:
    if _has_tool(ctx, "robot.get_tcp_pose"):
        return [float(v) for v in ctx.tool("robot.get_tcp_pose", arm_id=int(arm_id), origin_link_name="world")]
    res = ctx.tool("robot.get_ee_pose", arm_id=int(arm_id))
    pose = res["pose"] if isinstance(res, dict) and "pose" in res else res
    p = _se3_to_pose_list(pose)
    dx, dy, dz = _quat_rotate_wxyz(p[3:7], (0.0, 0.0, float(ee_to_tcp_z)))
    return [p[0] + dx, p[1] + dy, p[2] + dz, p[3], p[4], p[5], p[6]]


def _pose_list_to_se3(pose: list[float]) -> dict[str, dict[str, float]]:
    return {
        "position": {"x": float(pose[0]), "y": float(pose[1]), "z": float(pose[2])},
        "rotation": {"w": float(pose[3]), "x": float(pose[4]), "y": float(pose[5]), "z": float(pose[6])},
    }


def run(
    ctx: NodeContext,
    contact_pose: dict[str, Any] | None = None,
    arm_id: int = 0,
    wipe_dir: list[float] | None = None,
    surface_normal: list[float] | None = None,
    wipe_distance_m: float = 0.15,
    target_force_n: float = 6.0,
    delta_zero_n: float = 1.0,
    delta_col_n: float = 18.0,
    normal_gain_m_per_n: float = 0.0004,
    speed_m_s: float = 0.03,
    control_dt: float = 0.02,
) -> Output:
    """Slide along ``wipe_dir`` while regulating normal contact force ``f_u``."""
    u_hat = np.asarray(surface_normal if surface_normal is not None else [0.0, 0.0, 1.0], dtype=float)
    u_hat /= max(float(np.linalg.norm(u_hat)), 1e-8)

    s_raw = np.asarray(wipe_dir if wipe_dir is not None else [1.0, 0.0, 0.0], dtype=float)
    # Project wipe direction onto the tangent plane orthogonal to surface_normal
    s_hat = s_raw - float(np.dot(s_raw, u_hat)) * u_hat
    s_hat /= max(float(np.linalg.norm(s_hat)), 1e-8)

    command = np.asarray(_get_current_pose_list(ctx, int(arm_id)), dtype=float)
    step_m = float(speed_m_s) * float(control_dt)
    total_steps = max(1, int(round(float(wipe_distance_m) / max(step_m, 1e-6))))

    forces: list[float] = []
    detach_streak = 0
    route = "wiped"

    for _ in range(total_steps):
        wrench = np.asarray(ctx.tool("robot.get_tcp_force", arm_id=int(arm_id), origin_link_name="world"), dtype=float)
        # Environment-on-tool normal force along outward surface normal u_hat
        f_u = float(np.dot(wrench[:3], u_hat))
        forces.append(f_u)

        if f_u > float(delta_col_n):
            route = "failed"
            break
        if f_u < float(delta_zero_n):
            detach_streak += 1
            if detach_streak >= 10:
                route = "detached"
                break
        else:
            detach_streak = 0

        # B2 normal force regulation: push into surface (-u_hat) when f_u < f_c, lift (+u_hat) when f_u > f_c
        err_n = f_u - float(target_force_n)
        d_n = float(np.clip(err_n * float(normal_gain_m_per_n), -0.0015, 0.0015))
        command[:3] += s_hat * step_m + u_hat * d_n

        res = ctx.tool("robot.servol", pose=command.tolist(), arm_id=int(arm_id), origin_link_name="world")
        if isinstance(res, dict) and res.get("status") in ("cancelled", "unreachable", "timeout"):
            route = "failed"
            break

    if _has_tool(ctx, "robot.stop_arm"):
        ctx.tool("robot.stop_arm", arm_id=int(arm_id))
    actual = _get_current_pose_list(ctx, int(arm_id))
    mean_f = float(np.mean(forces)) if forces else 0.0
    return {
        "route": route,
        "ee_pose_after": _pose_list_to_se3(actual),
        "mean_normal_force_n": mean_f,
    }
