"""LfO NC-NC (PTG12, Bring) skill script.

Moves a held object through unconstrained free space to ``target_pose``
(A1 + B1 + B1):
    if s == goal_s AND t == goal_t AND u == goal_u: stop()
"""

from __future__ import annotations

from typing import Any, TypedDict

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
    dx, dy, dz = _quat_rotate_wxyz(p[3:7], (0.0, 0.0, float(ee_to_tcp_z)))
    return [p[0] + dx, p[1] + dy, p[2] + dz, p[3], p[4], p[5], p[6]]


def _move_linear(ctx: NodeContext, goal: list[float], arm_id: int, velocity: float, smooth_ori: bool = False) -> bool:
    if smooth_ori and _has_tool(ctx, "robot.movel_smooth_ori"):
        res = ctx.tool(
            "robot.movel_smooth_ori",
            pose=goal,
            arm_id=int(arm_id),
            velocity=float(velocity),
            origin_link_name="world",
        )
        status = res.get("status") if isinstance(res, dict) else "completed"
        return status not in ("cancelled", "stalled", "incomplete", "timeout", "unreachable")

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
    target_pose: dict[str, Any],
    arm_id: int = 0,
    velocity: float = 0.08,
    smooth_ori: bool = False,
) -> Output:
    """Move arm ``arm_id`` linearly in free space to ``target_pose``."""
    goal = _se3_to_pose_list(target_pose)
    ok = _move_linear(ctx, goal, int(arm_id), float(velocity), smooth_ori=bool(smooth_ori))
    after = _get_current_pose_list(ctx, int(arm_id))
    if not ok:
        return {"route": "failed", "ee_pose_after": _pose_list_to_se3(after)}
    return {"route": "arrived", "ee_pose_after": _pose_list_to_se3(after)}
