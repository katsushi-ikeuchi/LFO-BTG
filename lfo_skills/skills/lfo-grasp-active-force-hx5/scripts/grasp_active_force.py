"""LfO Grasp Skill (`lfo-grasp-active-force-hx5`): RSS-trained Active-force closure
(precision fingertip pinch, 3.5-7.0 cm, upright orientation-preserving) on the
20-DOF Robotis HX5-D20 right (`arm_id=0`) or left (`arm_id=1`) hand.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[4] / "models" / "hx5_rss_active_force.npz"

FINGER_LOWER = np.array([-1.57, -3.14, 0.0, 0.0] + [-0.6, 0.0, 0.0, 0.0] * 4, dtype=np.float32)
FINGER_UPPER = np.array([1.57, 0.0, 1.57, 1.57] + [0.6, 2.0, 1.57, 1.57] * 4, dtype=np.float32)

# Exact rotation from gripper0_eef to gripper0_hx5_d20_right_base: quat=(0.707107, 0, -0.707107, 0) (Ry(-90 deg))
_R_EEF_TO_PALM = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
_EEF_OFFSET_IN_GRIPPER = np.array([0.0, 0.0, 0.100], dtype=np.float64)


class Output(TypedDict):
    route: str
    grasp_steps: int
    total_finger_effort: float
    final_finger_q: list[float]


def _rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _quat_wxyz_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def hx5_fingertips_palm_local(finger_q: np.ndarray) -> np.ndarray:
    """Exact FK from redmond2 HX5-D20 base to the 5 fingertips in canonical right-palm frame.
    (Because left-hand joints are exact mirrors, using the same right-hand FK already yields
    the Y-mirrored fingertip positions expected by the shared policy.)
    """
    q = np.asarray(finger_q, dtype=np.float64).reshape(20)
    tips = np.zeros((5, 3), dtype=np.float32)

    # Thumb (joints 0..3: axes X, Z, X, X)
    p = np.array([-0.0125, 0.03493, 0.04475], dtype=np.float64)
    R = _rot_x(q[0])
    p = p + R @ np.array([0.039, 0.0, 0.0])
    R = R @ _rot_z(q[1])
    p = p + R @ np.array([0.0, 0.028, 0.0])
    R = R @ _rot_x(q[2])
    p = p + R @ np.array([0.0, 0.0355, 0.0])
    R = R @ _rot_x(q[3])
    p = p + R @ np.array([0.0, 0.03975, 0.0])
    tips[0] = p.astype(np.float32)

    # Index, Middle, Ring, Pinky (joints 4..19: axes X, Y, Y, Y)
    bases = [
        (-0.0015, 0.03608, 0.10275),
        (-0.0015, 0.00908, 0.11053),
        (-0.0015, -0.01792, 0.10475),
        (-0.0015, -0.04492, 0.08575),
    ]
    for fi, bpos in enumerate(bases, start=1):
        idx = fi * 4
        p = np.array(bpos, dtype=np.float64)
        R = _rot_x(q[idx + 0])
        p = p + R @ np.array([0.0165, 0.0, 0.0235])
        R = R @ _rot_y(q[idx + 1])
        p = p + R @ np.array([0.0, 0.0, 0.0355])
        R = R @ _rot_y(q[idx + 2])
        p = p + R @ np.array([0.0, 0.0, 0.0355])
        R = R @ _rot_y(q[idx + 3])
        p = p + R @ np.array([0.0, 0.0, 0.02425])
        tips[fi] = p.astype(np.float32)

    return tips


def _world_to_palm_local(target_world: np.ndarray, tcp_pose_wxyz: list[float], arm_id: int) -> np.ndarray:
    p_eef = np.asarray(tcp_pose_wxyz[:3], dtype=np.float64)
    R_eef = _quat_wxyz_to_rotmat(*[float(v) for v in tcp_pose_wxyz[3:7]])
    p_palm = p_eef - R_eef @ _EEF_OFFSET_IN_GRIPPER
    R_palm = R_eef @ _R_EEF_TO_PALM
    local = (R_palm.T @ (np.asarray(target_world, dtype=np.float64) - p_palm)).astype(np.float32)
    if int(arm_id) == 1:
        local[1] *= -1.0
    return local


def _preshape_q(half_size: list[float]) -> np.ndarray:
    dx = float(half_size[0])
    q = np.zeros(20, dtype=np.float32)
    open_bend = float(np.clip(0.42 - (dx - 0.0175) * 14.0, 0.12, 0.45))
    mcp_bend = float(np.clip(0.18 - (dx - 0.0175) * 8.0, 0.0, 0.22))
    for fi in range(1, 5):
        idx = fi * 4
        q[idx + 1] = mcp_bend
        q[idx + 2] = open_bend
        q[idx + 3] = open_bend * 0.85
    q[0] = 0.25
    q[1] = -1.745
    q[2] = float(np.clip(0.24 - (dx - 0.020) * 8.0, 0.05, 0.28))
    q[3] = 0.05
    return np.clip(q, FINGER_LOWER, FINGER_UPPER).astype(np.float32)


class _NumpySACActor:
    def __init__(self, npz_path: Path = DEFAULT_MODEL_PATH) -> None:
        d = np.load(npz_path)
        self.W0 = d["W0"].astype(np.float32)
        self.b0 = d["b0"].astype(np.float32)
        self.W1 = d["W1"].astype(np.float32)
        self.b1 = d["b1"].astype(np.float32)
        self.W_mu = d["W_mu"].astype(np.float32)
        self.b_mu = d["b_mu"].astype(np.float32)

    def predict(self, obs64: np.ndarray) -> np.ndarray:
        x = np.asarray(obs64, dtype=np.float32).reshape(-1)
        h1 = np.maximum(0.0, x @ self.W0 + self.b0)
        h2 = np.maximum(0.0, h1 @ self.W1 + self.b1)
        return np.tanh(h2 @ self.W_mu + self.b_mu).astype(np.float32)


_ACTOR_CACHE: _NumpySACActor | None = None


def _get_actor() -> _NumpySACActor:
    global _ACTOR_CACHE
    if _ACTOR_CACHE is None:
        _ACTOR_CACHE = _NumpySACActor()
    return _ACTOR_CACHE


def run(
    ctx: NodeContext,
    target_object_pos: list[float] | None = None,
    object_half_size: list[float] | None = None,
    max_steps: int = 45,
    effort_threshold: float = 18.0,
    arm_id: int = 0,
    min_effort_n: float = 12.0,
    apply_preshape: bool = False,
) -> Output:
    """Execute closed-loop Active-force closure on the Robotis HX5-D20 hand."""
    actor = _get_actor()
    akw = {"arm_id": int(arm_id)} if int(arm_id) != 0 else {}
    half_size = list(object_half_size if object_half_size is not None else [0.025, 0.025, 0.025])[:3]
    size_arr = np.asarray(half_size, dtype=np.float32)

    if apply_preshape:
        pre_q = _preshape_q(half_size)
        ctx.tool("robot.set_hand_qpos", finger_qpos=pre_q.tolist(), sub_steps=6, **akw)

    state: dict[str, Any] = ctx.tool("robot.get_hand_state", **akw)
    cur_q = np.asarray(state["finger_qpos"], dtype=np.float32).copy()
    if len(cur_q) != 20:
        cur_q = _preshape_q(half_size)

    prev_action = np.zeros(2, dtype=np.float32)
    stable_count = 0
    total_effort = 0.0
    steps_done = 0

    for step_idx in range(1, int(max_steps) + 1):
        steps_done = step_idx
        state = ctx.tool("robot.get_hand_state", **akw)
        finger_q = np.asarray(state["finger_qpos"], dtype=np.float32)[:20]
        finger_eff = np.asarray(state["finger_efforts"], dtype=np.float32)[:20]

        if target_object_pos is not None:
            tcp = ctx.tool("robot.get_tcp_pose", **akw)
            obj_local = _world_to_palm_local(np.asarray(target_object_pos[:3], dtype=np.float64), tcp, int(arm_id))
        else:
            obj_local = np.array([0.08, 0.0, 0.08], dtype=np.float32)

        tips_local = hx5_fingertips_palm_local(finger_q)
        eff_norm = np.clip(finger_eff, -20.0, 20.0) / 20.0
        obs64 = np.concatenate(
            [
                obj_local,
                size_arr,
                tips_local.reshape(15),
                finger_q,
                eff_norm,
                prev_action,
                np.array([step_idx / float(max_steps)], dtype=np.float32),
            ]
        ).astype(np.float32)

        action = np.clip(actor.predict(obs64), -1.0, 1.0)
        prev_action = action.copy()

        d_thumb = float(action[0]) * 0.025
        d_finger = float(action[1]) * 0.032
        cur_q[2] = float(np.clip(cur_q[2] + d_thumb, 0.0, 1.35))
        cur_q[3] = float(np.clip(cur_q[3] + d_thumb, 0.0, 1.35))
        for fi in range(1, 5):
            idx = fi * 4
            cur_q[idx + 1] = float(np.clip(cur_q[idx + 1] + d_finger, 0.0, 1.45))
            cur_q[idx + 2] = float(np.clip(cur_q[idx + 2] + d_finger, 0.0, 1.35))
            cur_q[idx + 3] = float(np.clip(cur_q[idx + 3] + d_finger, 0.0, 1.35))
        cur_q = np.clip(cur_q, FINGER_LOWER, FINGER_UPPER)

        res = ctx.tool("robot.set_hand_qpos", finger_qpos=cur_q.tolist(), sub_steps=3, **akw)
        total_effort = float(res.get("total_finger_effort", float(np.sum(np.abs(finger_eff)))))

        if total_effort > float(effort_threshold) and step_idx >= 14:
            stable_count += 1
        else:
            stable_count = 0
        if stable_count >= 4:
            break

    route = "grasped" if total_effort >= float(min_effort_n) else "not_grasped"
    print(f"[lfo-grasp-active-force-hx5 arm_id={int(arm_id)}] steps={steps_done} effort={total_effort:.2f} route={route}")
    return {
        "route": route,
        "grasp_steps": steps_done,
        "total_finger_effort": total_effort,
        "final_finger_q": [float(v) for v in cur_q],
    }
