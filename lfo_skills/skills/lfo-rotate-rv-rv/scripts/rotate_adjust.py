"""LfO RV-RV (PTG52, Door-adjust / Revolute Intrastate Rotation) skill script.

Rotates a grasped handle, door, or lever around ``rotation_axis`` by a signed
``goal_angle_rad`` while suppressing orthogonal constraint forces f_t, f_u
(A1 + B3 + B3) and updating hand orientation along the arc (Fig. 41):
    if |f_t| > delta_col: adjust()
    if |f_u| > delta_col: adjust()
    if s == goal_s: stop()
"""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    route: str
    ee_pose_after: dict[str, Any]
    rotated_angle_rad: float
    final_tangent_dir: dict[str, float]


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


def _quat_wxyz_to_rot(q_wxyz: np.ndarray) -> Rotation:
    return Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])


def _rot_to_quat_wxyz(rot: Rotation) -> np.ndarray:
    xyzw = rot.as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=float)


def run(
    ctx: NodeContext,
    ee_pose_before: dict[str, Any] | None = None,
    arm_id: int = 0,
    rotation_axis: list[float] | None = None,
    initial_tangent_dir: list[float] | None = None,
    radius_m: float = 0.20,
    goal_angle_rad: float = 0.35,
    angular_speed_rad_s: float = 0.25,
    constraint_force_threshold_n: float = 1.5,
    force_limit_n: float = 20.0,
    direction_gain_per_n: float = 0.015,
    control_dt: float = 0.02,
) -> Output:
    """Adjust revolute angle around ``rotation_axis`` by ``goal_angle_rad`` with B3 force compliance."""
    sign = 1.0 if float(goal_angle_rad) >= 0.0 else -1.0
    axis = np.asarray(rotation_axis if rotation_axis is not None else [0.0, 0.0, 1.0], dtype=float)
    axis = (sign * axis) / max(float(np.linalg.norm(axis)), 1e-8)

    c_t = np.asarray(initial_tangent_dir if initial_tangent_dir is not None else [0.0, 1.0, 0.0], dtype=float)
    c_t = sign * c_t
    c_t = c_t - float(np.dot(c_t, axis)) * axis
    c_t /= max(float(np.linalg.norm(c_t)), 1e-8)

    command = np.asarray(_get_current_pose_list(ctx, int(arm_id)), dtype=float)
    baseline = np.asarray(ctx.tool("robot.get_tcp_force", arm_id=int(arm_id), origin_link_name="world"), dtype=float)

    target_angle = abs(float(goal_angle_rad))
    d_theta_nom = float(angular_speed_rad_s) * float(control_dt)
    total_steps = max(1, int(round(target_angle / max(d_theta_nom, 1e-6)))) if target_angle > 0.0 else 0
    rotated = 0.0
    route = "adjusted"

    for _ in range(total_steps):
        wrench = np.asarray(ctx.tool("robot.get_tcp_force", arm_id=int(arm_id), origin_link_name="world"), dtype=float)
        delta_f = wrench[:3] - baseline[:3]
        if float(np.linalg.norm(delta_f)) > float(force_limit_n):
            route = "failed"
            break

        # Orthogonal constrained axes T (axis) and U (radial = axis x c_t)
        u_hat = np.cross(axis, c_t)
        u_hat /= max(float(np.linalg.norm(u_hat)), 1e-8)
        f_t = float(np.dot(delta_f, axis))
        f_u = float(np.dot(delta_f, u_hat))

        # B3: update tangential direction c_{t+1} = (c_t + delta_c) / |c_t + delta_c|
        delta_c = np.zeros(3, dtype=float)
        if abs(f_t) > float(constraint_force_threshold_n):
            delta_c += axis * float(np.clip(f_t * float(direction_gain_per_n), -0.05, 0.05))
        if abs(f_u) > float(constraint_force_threshold_n):
            delta_c += u_hat * float(np.clip(f_u * float(direction_gain_per_n), -0.05, 0.05))

        d_theta = min(d_theta_nom, max(target_angle - rotated, 0.0))
        step_rot = Rotation.from_rotvec(axis * d_theta)
        c_next = step_rot.apply(c_t) + delta_c
        c_t = c_next / max(float(np.linalg.norm(c_next)), 1e-8)

        # Infinitesimal translation along tangent + hand orientation rotation (Fig. 41)
        if float(radius_m) > 0.0:
            command[:3] += c_t * (float(radius_m) * d_theta)
        cur_rot = _quat_wxyz_to_rot(command[3:7])
        command[3:7] = _rot_to_quat_wxyz(step_rot * cur_rot)

        res = ctx.tool("robot.servol", pose=command.tolist(), arm_id=int(arm_id), origin_link_name="world")
        if isinstance(res, dict) and res.get("status") in ("cancelled", "unreachable", "timeout"):
            route = "failed"
            break
        rotated += d_theta

    if _has_tool(ctx, "robot.stop_arm"):
        ctx.tool("robot.stop_arm", arm_id=int(arm_id))
    actual = _get_current_pose_list(ctx, int(arm_id))
    return {
        "route": route,
        "ee_pose_after": _pose_list_to_se3(actual),
        "rotated_angle_rad": float(sign * rotated),
        "final_tangent_dir": {"x": float(c_t[0]), "y": float(c_t[1]), "z": float(c_t[2])},
    }
