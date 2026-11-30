"""LfO OR-RV (PTG51, Door-open / Revolute Detach Rotation) skill script.

Executes a constrained curvilinear rotation around ``rotation_axis`` until
``goal_angle_rad`` is reached (A3 + B3 + B3):
    if f_t > delta_col: adjust()
    if f_u > delta_col: adjust()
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


def _pose_list_to_se3(pose: list[float]) -> dict[str, list[float]]:
    return {
        "position": [float(pose[0]), float(pose[1]), float(pose[2])],
        "rotation": [float(pose[3]), float(pose[4]), float(pose[5]), float(pose[6])],
    }


def _quat_wxyz_to_rot(q_wxyz: np.ndarray) -> Rotation:
    return Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])


def _rot_to_quat_wxyz(rot: Rotation) -> np.ndarray:
    xyzw = rot.as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=float)


def run(
    ctx: NodeContext,
    ee_pose_at_grasp: dict[str, Any] | None = None,
    arm_id: int = 0,
    rotation_axis: list[float] | None = None,
    initial_tangent_dir: list[float] | None = None,
    radius_m: float = 0.20,
    goal_angle_rad: float = 0.785,
    angular_speed_rad_s: float = 0.30,
    constraint_force_threshold_n: float = 1.5,
    force_limit_n: float = 20.0,
    direction_gain_per_n: float = 0.015,
    control_dt: float = 0.02,
) -> Output:
    """Rotate around ``rotation_axis`` by ``goal_angle_rad`` with B3 force compliance."""
    axis = np.asarray(rotation_axis if rotation_axis is not None else [0.0, 0.0, 1.0], dtype=float)
    axis /= max(float(np.linalg.norm(axis)), 1e-8)

    c_t = np.asarray(initial_tangent_dir if initial_tangent_dir is not None else [0.0, 1.0, 0.0], dtype=float)
    c_t = c_t - float(np.dot(c_t, axis)) * axis
    c_t /= max(float(np.linalg.norm(c_t)), 1e-8)

    command = np.asarray(ctx.tool("robot.get_tcp_pose", arm_id=int(arm_id), origin_link_name="world"), dtype=float)
    baseline = np.asarray(ctx.tool("robot.get_tcp_force", arm_id=int(arm_id), origin_link_name="world"), dtype=float)

    d_theta = float(angular_speed_rad_s) * float(control_dt)
    total_steps = max(1, int(round(abs(float(goal_angle_rad)) / max(d_theta, 1e-6))))
    sign = 1.0 if float(goal_angle_rad) >= 0.0 else -1.0
    rotated = 0.0
    route = "rotated"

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
            delta_c += axis * float(np.clip(f_t * direction_gain_per_n, -0.05, 0.05))
        if abs(f_u) > float(constraint_force_threshold_n):
            delta_c += u_hat * float(np.clip(f_u * direction_gain_per_n, -0.05, 0.05))

        # Advance nominal tangent direction along the circular arc by sign * d_theta
        step_rot = Rotation.from_rotvec(axis * (sign * d_theta))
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

    ctx.tool("robot.stop_arm", arm_id=int(arm_id))
    actual = list(ctx.tool("robot.get_tcp_pose", arm_id=int(arm_id), origin_link_name="world"))
    return {
        "route": route,
        "ee_pose_after": _pose_list_to_se3(actual),
        "rotated_angle_rad": float(sign * rotated),
    }
