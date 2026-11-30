"""LfO NC-PC-a (PTG13, Place) skill script.

Moves a held object along the attach direction S until opposing wrist force
exceeds ``force_threshold_n`` (A2 + B1 + B1):
    if f_s > delta_zero AND t == goal_t AND u == goal_u: stop()
"""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    route: str
    contact_pose: dict[str, Any]
    peak_force_n: float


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
    ee_pose_before: dict[str, Any] | None = None,
    arm_id: int = 0,
    attach_dir: list[float] | None = None,
    force_threshold_n: float = 2.5,
    force_limit_n: float = 20.0,
    speed_m_s: float = 0.02,
    max_distance_m: float = 0.15,
    control_dt: float = 0.02,
) -> Output:
    """Advance along ``attach_dir`` with ``servol`` until ``f_s > force_threshold_n``."""
    s_hat = np.asarray(attach_dir if attach_dir is not None else [0.0, 0.0, -1.0], dtype=float)
    s_hat = s_hat / max(float(np.linalg.norm(s_hat)), 1e-8)

    command = np.asarray(_get_current_pose_list(ctx, int(arm_id)), dtype=float)
    baseline = np.asarray(ctx.tool("robot.get_tcp_force", arm_id=int(arm_id), origin_link_name="world"), dtype=float)

    step_m = float(speed_m_s) * float(control_dt)
    max_steps = max(1, int(round(float(max_distance_m) / max(step_m, 1e-6))))
    peak_force = 0.0
    contacted = False

    for _ in range(max_steps):
        command[:3] += s_hat * step_m
        res = ctx.tool("robot.servol", pose=command.tolist(), arm_id=int(arm_id), origin_link_name="world")
        if isinstance(res, dict) and res.get("status") in ("cancelled", "unreachable", "timeout"):
            break
        wrench = np.asarray(ctx.tool("robot.get_tcp_force", arm_id=int(arm_id), origin_link_name="world"), dtype=float)
        delta_f = wrench[:3] - baseline[:3]
        # Opposing drag force along -s_hat (environment-on-tool sign convention)
        f_s = float(-np.dot(delta_f, s_hat))
        f_mag = float(np.linalg.norm(delta_f))
        peak_force = max(peak_force, f_s)
        if f_mag > float(force_limit_n):
            break
        if f_s > float(force_threshold_n):
            contacted = True
            break

    if _has_tool(ctx, "robot.stop_arm"):
        ctx.tool("robot.stop_arm", arm_id=int(arm_id))
    actual = _get_current_pose_list(ctx, int(arm_id))
    return {
        "route": "contacted" if contacted else "failed",
        "contact_pose": _pose_list_to_se3(actual),
        "peak_force_n": float(peak_force),
    }
