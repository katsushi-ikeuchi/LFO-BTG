"""LfO PR-OP (PTG33, Drawer-close / Prismatic Force-Terminated Translation) skill script.

Pushes a grasped drawer or constrained prismatic object along ``push_dir`` while
suppressing orthogonal constraint forces f_t, f_u (B3 + B3) until opposing drag
force exceeds ``stop_force_threshold_n`` (A2):
    if |f_t| > delta_col: adjust()
    if |f_u| > delta_col: adjust()
    if f_s > delta_zero: stop()
"""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    route: str
    ee_pose_after: dict[str, Any]
    moved_distance_m: float
    final_drag_force_n: float
    final_slide_dir: dict[str, float]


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


def _orthonormal_basis(s_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.array([0.0, 0.0, 1.0], dtype=float) if abs(float(s_hat[2])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=float)
    t_hat = np.cross(ref, s_hat)
    t_hat /= max(float(np.linalg.norm(t_hat)), 1e-8)
    u_hat = np.cross(s_hat, t_hat)
    u_hat /= max(float(np.linalg.norm(u_hat)), 1e-8)
    return t_hat, u_hat


def run(
    ctx: NodeContext,
    ee_pose_before: dict[str, Any] | None = None,
    arm_id: int = 0,
    push_dir: list[float] | None = None,
    max_distance_m: float = 0.35,
    speed_m_s: float = 0.05,
    stop_force_threshold_n: float = 3.0,
    stop_confirm_steps: int = 2,
    constraint_force_threshold_n: float = 1.5,
    force_limit_n: float = 25.0,
    direction_gain_per_n: float = 0.015,
    control_dt: float = 0.02,
) -> Output:
    """Push along ``push_dir`` with B3 force compliance until opposing drag force ``f_s > delta_zero``."""
    c_t = np.asarray(push_dir if push_dir is not None else [1.0, 0.0, 0.0], dtype=float)
    c_t /= max(float(np.linalg.norm(c_t)), 1e-8)

    command = np.asarray(_get_current_pose_list(ctx, int(arm_id)), dtype=float)
    baseline = np.asarray(ctx.tool("robot.get_tcp_force", arm_id=int(arm_id), origin_link_name="world"), dtype=float)

    step_m = float(speed_m_s) * float(control_dt)
    max_steps = max(1, int(round(abs(float(max_distance_m)) / max(step_m, 1e-6))))
    confirm_needed = max(1, int(stop_confirm_steps))
    stop_streak = 0
    moved = 0.0
    last_f_s = 0.0
    route = "failed"

    for _ in range(max_steps):
        wrench = np.asarray(ctx.tool("robot.get_tcp_force", arm_id=int(arm_id), origin_link_name="world"), dtype=float)
        delta_f = wrench[:3] - baseline[:3]
        f_s = float(-np.dot(delta_f, c_t))
        last_f_s = f_s

        if float(np.linalg.norm(delta_f)) > float(force_limit_n):
            route = "failed"
            break

        # A2: terminate when opposing drag force exceeds delta_zero
        if f_s > float(stop_force_threshold_n):
            stop_streak += 1
            if stop_streak >= confirm_needed:
                route = "closed"
                break
        else:
            stop_streak = 0

        # Two orthogonal constrained axes T, U
        t_hat, u_hat = _orthonormal_basis(c_t)
        f_t = float(np.dot(delta_f, t_hat))
        f_u = float(np.dot(delta_f, u_hat))

        # B3: update feasible displacement direction c_{t+1} = (c_t + delta_c) / |c_t + delta_c|
        delta_c = np.zeros(3, dtype=float)
        if abs(f_t) > float(constraint_force_threshold_n):
            delta_c += t_hat * float(np.clip(f_t * float(direction_gain_per_n), -0.05, 0.05))
        if abs(f_u) > float(constraint_force_threshold_n):
            delta_c += u_hat * float(np.clip(f_u * float(direction_gain_per_n), -0.05, 0.05))

        c_next = c_t + delta_c
        c_t = c_next / max(float(np.linalg.norm(c_next)), 1e-8)

        command[:3] += c_t * step_m

        res = ctx.tool("robot.servol", pose=command.tolist(), arm_id=int(arm_id), origin_link_name="world")
        if isinstance(res, dict) and res.get("status") in ("cancelled", "unreachable", "timeout"):
            route = "failed"
            break
        moved += step_m

    if _has_tool(ctx, "robot.stop_arm"):
        ctx.tool("robot.stop_arm", arm_id=int(arm_id))
    actual = _get_current_pose_list(ctx, int(arm_id))
    return {
        "route": route,
        "ee_pose_after": _pose_list_to_se3(actual),
        "moved_distance_m": float(moved),
        "final_drag_force_n": float(last_f_s),
        "final_slide_dir": {"x": float(c_t[0]), "y": float(c_t[1]), "z": float(c_t[2])},
    }
