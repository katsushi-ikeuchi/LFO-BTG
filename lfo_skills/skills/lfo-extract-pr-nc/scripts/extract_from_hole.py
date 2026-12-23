"""LfO PR-NC (Extraction / Pull-out from Hole) skill script.

Pulls a grasped peg, bolt, or flange out of a constrained hole (PR) into free
space (NC) along ``extract_dir`` (A1 + B8 + B8):
    if BeforeTransition:
        if |f_t| > delta_col: adjust()
        if |f_u| > delta_col: adjust()
    if AfterTransition:
        if s == goal_s AND t == goal_t AND u == goal_u: stop()
"""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    route: str
    ee_pose_after: dict[str, Any]
    extracted_distance_m: float
    final_extract_dir: dict[str, float]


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
    extract_dir: list[float] | None = None,
    hole_exit_distance_m: float = 0.06,
    goal_distance_m: float = 0.12,
    goal_pose: dict[str, Any] | None = None,
    speed_m_s: float = 0.04,
    lateral_force_threshold_n: float = 1.5,
    force_limit_n: float = 25.0,
    direction_gain_per_n: float = 0.015,
    control_dt: float = 0.02,
) -> Output:
    """Extract a held part from a constrained hole (PR) into free space (NC)."""
    c_t = np.asarray(extract_dir if extract_dir is not None else [0.0, 0.0, 1.0], dtype=float)
    c_t /= max(float(np.linalg.norm(c_t)), 1e-8)

    exit_dist = max(0.0, float(hole_exit_distance_m))
    target_dist = max(exit_dist, abs(float(goal_distance_m)))

    command = np.asarray(_get_current_pose_list(ctx, int(arm_id)), dtype=float)
    baseline = np.asarray(ctx.tool("robot.get_tcp_force", arm_id=int(arm_id), origin_link_name="world"), dtype=float)

    step_m = float(speed_m_s) * float(control_dt)
    moved = 0.0
    route = "extracted"

    # Phase 1 (BeforeTransition): PR constrained extraction with B8/B3 lateral compliance
    pre_steps = max(1, int(round(exit_dist / max(step_m, 1e-6)))) if exit_dist > 0.0 else 0
    for _ in range(pre_steps):
        wrench = np.asarray(ctx.tool("robot.get_tcp_force", arm_id=int(arm_id), origin_link_name="world"), dtype=float)
        delta_f = wrench[:3] - baseline[:3]
        if float(np.linalg.norm(delta_f)) > float(force_limit_n):
            route = "jammed"
            break

        t_hat, u_hat = _orthonormal_basis(c_t)
        f_t = float(np.dot(delta_f, t_hat))
        f_u = float(np.dot(delta_f, u_hat))

        delta_c = np.zeros(3, dtype=float)
        if abs(f_t) > float(lateral_force_threshold_n):
            delta_c += t_hat * float(np.clip(f_t * float(direction_gain_per_n), -0.05, 0.05))
        if abs(f_u) > float(lateral_force_threshold_n):
            delta_c += u_hat * float(np.clip(f_u * float(direction_gain_per_n), -0.05, 0.05))

        c_next = c_t + delta_c
        c_t = c_next / max(float(np.linalg.norm(c_next)), 1e-8)

        ds = min(step_m, max(exit_dist - moved, 0.0))
        command[:3] += c_t * ds
        res = ctx.tool("robot.servol", pose=command.tolist(), arm_id=int(arm_id), origin_link_name="world")
        if isinstance(res, dict) and res.get("status") in ("cancelled", "unreachable", "timeout"):
            route = "failed"
            break
        moved += ds

    # Phase 2 (AfterTransition): NC unconstrained free-space positioning to goal
    if route == "extracted":
        if goal_pose is not None:
            goal_p = np.asarray(_se3_to_pose_list(goal_pose), dtype=float)
            diff = goal_p[:3] - command[:3]
            rem_dist = float(np.linalg.norm(diff))
            post_steps = max(1, int(round(rem_dist / max(step_m, 1e-6)))) if rem_dist > 1e-5 else 0
            start_pos = command[:3].copy()
            for i in range(1, post_steps + 1):
                alpha = i / float(post_steps)
                command[:3] = start_pos + diff * alpha
                res = ctx.tool("robot.servol", pose=command.tolist(), arm_id=int(arm_id), origin_link_name="world")
                if isinstance(res, dict) and res.get("status") in ("cancelled", "unreachable", "timeout"):
                    route = "failed"
                    break
            if route == "extracted":
                moved += rem_dist
        else:
            rem_dist = max(0.0, target_dist - moved)
            post_steps = max(1, int(round(rem_dist / max(step_m, 1e-6)))) if rem_dist > 1e-5 else 0
            for _ in range(post_steps):
                ds = min(step_m, max(target_dist - moved, 0.0))
                command[:3] += c_t * ds
                res = ctx.tool("robot.servol", pose=command.tolist(), arm_id=int(arm_id), origin_link_name="world")
                if isinstance(res, dict) and res.get("status") in ("cancelled", "unreachable", "timeout"):
                    route = "failed"
                    break
                moved += ds

    if _has_tool(ctx, "robot.stop_arm"):
        ctx.tool("robot.stop_arm", arm_id=int(arm_id))
    actual = _get_current_pose_list(ctx, int(arm_id))
    return {
        "route": route,
        "ee_pose_after": _pose_list_to_se3(actual),
        "extracted_distance_m": float(moved),
        "final_extract_dir": {"x": float(c_t[0]), "y": float(c_t[1]), "z": float(c_t[2])},
    }
