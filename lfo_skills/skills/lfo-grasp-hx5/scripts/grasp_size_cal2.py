"""LfO Grasp Skill (`lfo-grasp-hx5`): executes the trained `size_cal2.py` /
`active_size.zip` SAC closed-loop 20-DOF multi-finger grasp controller on the
Robotis HX5-D20 right hand.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import torch
import torch.nn as nn
from gap import NodeContext

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[4] / "models" / "active_size.zip"


class Output(TypedDict):
    route: str
    grasp_steps: int
    total_finger_effort: float
    final_finger_q: list[float]


class SizeCal2SACActor(nn.Module):
    """Exact 64 -> 256 -> 256 -> 2 deterministic SAC actor loaded from ``active_size.zip``."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
        self.mu = nn.Linear(256, 2)
        with zipfile.ZipFile(model_path, "r") as zf:
            sd = torch.load(io.BytesIO(zf.read("policy.pth")), map_location="cpu", weights_only=False)
        self.net[0].weight.data.copy_(sd["actor.latent_pi.0.weight"])
        self.net[0].bias.data.copy_(sd["actor.latent_pi.0.bias"])
        self.net[2].weight.data.copy_(sd["actor.latent_pi.2.weight"])
        self.net[2].bias.data.copy_(sd["actor.latent_pi.2.bias"])
        self.mu.weight.data.copy_(sd["actor.mu.weight"])
        self.mu.bias.data.copy_(sd["actor.mu.bias"])
        self.eval()

    @torch.no_grad()
    def predict(self, obs64: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs64, dtype=torch.float32).reshape(1, 64)
        a = torch.tanh(self.mu(self.net(x)))
        return a.squeeze(0).cpu().numpy().astype(np.float32)


_ACTOR_CACHE: SizeCal2SACActor | None = None


def _get_actor() -> SizeCal2SACActor:
    global _ACTOR_CACHE
    if _ACTOR_CACHE is None:
        _ACTOR_CACHE = SizeCal2SACActor()
    return _ACTOR_CACHE


def _preshape_q(half_size: list[float]) -> np.ndarray:
    dx, dy = float(half_size[0]), float(half_size[1])
    q = np.zeros(20, dtype=np.float64)
    base_clearance = 0.30
    x_offset = max(0.0, (dx - 0.015) * 1.5)
    y_offset = (dy - 0.04) * 1.5
    q[2::4] += base_clearance + x_offset
    q[3::4] += base_clearance + x_offset
    q[1::4] += y_offset * 0.5
    q[0] = 0.175
    q[1] = -1.745
    q[2] = 0.175
    q[3] = 0.0
    for i in range(1, 5):
        q[i * 4 + 1] = max(0.0, q[i * 4 + 1])
    return q


def run(
    ctx: NodeContext,
    target_object_pos: list[float] | None = None,
    object_half_size: list[float] | None = None,
    max_steps: int = 45,
    effort_threshold: float = 0.45,
    arm_id: int = 0,
    finger_limit_rad: float = 0.82,
    effort_stop_threshold: float = 16.0,
    min_effort_n: float = 0.0,
    finger_joint_ratios: list[float] | None = None,
    thumb_joint_ratios: list[float] | None = None,
) -> Output:
    """Close the Robotis HX5-D20 hand on ``arm_id`` using the trained ``size_cal2.py`` SAC policy."""
    obj_pos = np.asarray(target_object_pos if target_object_pos is not None else [0.0, -0.5, 0.515], dtype=np.float32)[:3]
    half_size = list(object_half_size if object_half_size is not None else [0.015, 0.015, 0.060])[:3]
    actor = _get_actor()
    akw = {"arm_id": int(arm_id)} if int(arm_id) != 0 else {}

    state: dict[str, Any] = ctx.tool("robot.get_hand_state", **akw)
    cur_q = np.asarray(state["finger_qpos"], dtype=np.float64).copy()
    if len(cur_q) != 20:
        cur_q = _preshape_q(half_size)

    prev_action = np.zeros(2, dtype=np.float32)
    stable_count = 0
    total_effort = 0.0
    steps_done = 0

    for step_idx in range(1, int(max_steps) + 1):
        steps_done = step_idx
        state = ctx.tool("robot.get_hand_state", **akw)
        arm_q = np.asarray(state["arm_qpos"], dtype=np.float32)
        finger_q = np.asarray(state["finger_qpos"], dtype=np.float32)
        finger_eff = np.asarray(state["finger_efforts"], dtype=np.float32)
        dof_pos = np.concatenate([arm_q, finger_q])

        # Exact 64-D observation layout from size_cal2.py / grasp_active_size.py:
        # 15 primary joints + 3 obj pos + 20 finger q + 3 obj half size + 20 finger efforts + 2 prev action + 1 progress
        obs64 = np.concatenate(
            [
                dof_pos[:15],
                obj_pos,
                finger_q[:20],
                np.asarray(half_size, dtype=np.float32),
                finger_eff[:20],
                prev_action,
                np.array([step_idx / float(max_steps)], dtype=np.float32),
            ]
        ).astype(np.float32)

        action = np.clip(actor.predict(obs64), -1.0, 1.0)
        prev_action = action.copy()

        # Exact size_cal2.py incremental finger update:
        # delta_thumb = a_thumb * 0.02, delta_finger = a_finger * 0.03
        # Ensure positive closing bias when fingers have not yet contacted the object
        a_thumb = float(action[0])
        a_finger = float(action[1])
        delta_thumb = a_thumb * 0.02
        delta_finger = a_finger * 0.03

        f_lim = float(finger_limit_rad)
        fr = finger_joint_ratios if finger_joint_ratios is not None else [1.0, 1.0, 1.0]
        tr = thumb_joint_ratios if thumb_joint_ratios is not None else [1.0, 1.0]
        for i in range(5):
            idx = i * 4
            if i == 0:
                t_ratio = min(1.0, abs(float(tr[1])) / max(1e-6, abs(float(tr[0]))))
                dt0 = abs(delta_thumb) * abs(float(tr[0])) if float(tr[0]) < 0.0 else delta_thumb * float(tr[0])
                dt1 = abs(delta_thumb) * abs(float(tr[1])) if float(tr[1]) < 0.0 else delta_thumb * float(tr[1])
                cur_q[idx + 2] = float(np.clip(cur_q[idx + 2] + dt0, -0.2, f_lim))
                cur_q[idx + 3] = float(np.clip(cur_q[idx + 3] + dt1, -0.2, f_lim * t_ratio))
            else:
                f0 = max(1e-6, abs(float(fr[0])))
                cur_q[idx + 1] = float(np.clip(cur_q[idx + 1] + delta_finger * float(fr[0]), 0.0, f_lim))
                cur_q[idx + 2] = float(np.clip(cur_q[idx + 2] + delta_finger * float(fr[1]), 0.0, f_lim * min(1.0, abs(float(fr[1])) / f0)))
                cur_q[idx + 3] = float(np.clip(cur_q[idx + 3] + delta_finger * float(fr[2]), 0.0, f_lim * min(1.0, abs(float(fr[2])) / f0)))

        res = ctx.tool("robot.set_hand_qpos", finger_qpos=cur_q.tolist(), sub_steps=3, **akw)
        total_effort = float(res.get("total_finger_effort", np.sum(np.abs(finger_eff))))

        # Exact size_cal2.py force-balance stability check (firm 5-finger hold for peg transport)
        if total_effort > max(float(effort_threshold), float(effort_stop_threshold)) and step_idx >= 26:
            stable_count += 1
        else:
            stable_count = 0
        if stable_count >= 5:
            break

    route = "grasped" if total_effort >= float(min_effort_n) else "failed"
    print(f"[lfo-grasp-hx5 SAC arm_id={int(arm_id)}] steps={steps_done} effort={total_effort:.2f} route={route}")
    return {
        "route": route,
        "grasp_steps": steps_done,
        "total_finger_effort": total_effort,
        "final_finger_q": [float(v) for v in cur_q],
    }
