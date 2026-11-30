"""LfO PC-NC-a (PTG11, Pick-up) skill script.

Detaches an already-grasped object from a supporting surface along the
detachment direction S (A3 + B1 + B1):
    if s == goal_s AND t == goal_t AND u == goal_u: stop()
"""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    route: str
    ee_pose_after: dict[str, Any]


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


def _pose_list_to_se3(pose: list[float]) -> dict[str, dict[str, float]]:
    return {
        "position": {"x": float(pose[0]), "y": float(pose[1]), "z": float(pose[2])},
        "rotation": {"w": float(pose[3]), "x": float(pose[4]), "y": float(pose[5]), "z": float(pose[6])},
    }


def _quat_rotate_wxyz(q: list[float], v: tuple[float, float, float]) -> tuple[float, float, float]:
    """Rotate 3D vector ``v`` by unit quaternion ``q = [w, x, y, z]``."""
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
    # Standard GaP/LIBERO ``robot.get_ee_pose`` returns the hand link frame
    # while ``go_to_pose_cartesian`` expects the fingertip TCP frame (default
    # tcp_offset = [0, 0, -0.10] in link frame -> TCP is +0.10 along link +Z).
    dx, dy, dz = _quat_rotate_wxyz(p[3:7], (0.0, 0.0, float(ee_to_tcp_z)))
    return [p[0] + dx, p[1] + dy, p[2] + dz, p[3], p[4], p[5], p[6]]


def _move_linear(ctx: NodeContext, goal: list[float], arm_id: int, velocity: float) -> bool:
    if _has_tool(ctx, "robot.movel"):
        res = ctx.tool(
            "robot.movel",
            pose=goal,
            arm_id=int(arm_id),
            velocity=float(velocity),
            origin_link_name="world",
        )
        status = res.get("status") if isinstance(res, dict) else "completed"
        if status in ("cancelled", "stalled", "incomplete", "timeout", "unreachable"):
            if _has_tool(ctx, "robot.stop_arm"):
                ctx.tool("robot.stop_arm", arm_id=int(arm_id))
            return False
        return True

    se3_goal = _pose_list_to_se3(goal)
    try:
        if _has_tool(ctx, "robot.go_to_pose_cartesian"):
            ctx.tool("robot.go_to_pose_cartesian", pose=se3_goal, arm_id=int(arm_id))
        else:
            ctx.tool("robot.go_to_pose", pose=se3_goal, arm_id=int(arm_id))
        return True
    except Exception:
        return False


def run(
    ctx: NodeContext,
    ee_pose_at_grasp: dict[str, Any] | None = None,
    arm_id: int = 0,
    detach_dir: list[float] | None = None,
    lift_distance_m: float = 0.10,
    velocity: float = 0.06,
) -> Output:
    """Lift a grasped object along ``detach_dir`` by ``lift_distance_m``."""
    direction = np.asarray(detach_dir if detach_dir is not None else [0.0, 0.0, 1.0], dtype=float)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-8:
        direction = np.array([0.0, 0.0, 1.0], dtype=float)
    else:
        direction = direction / norm

    current = _get_current_pose_list(ctx, int(arm_id))
    goal = list(current)
    goal[0] += float(direction[0] * lift_distance_m)
    goal[1] += float(direction[1] * lift_distance_m)
    goal[2] += float(direction[2] * lift_distance_m)

    ok = _move_linear(ctx, goal, int(arm_id), float(velocity))
    after = _get_current_pose_list(ctx, int(arm_id))
    if not ok:
        return {"route": "failed", "ee_pose_after": _pose_list_to_se3(after)}
    return {"route": "detached", "ee_pose_after": _pose_list_to_se3(after)}
