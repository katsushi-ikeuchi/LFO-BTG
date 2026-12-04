"""Bellevue — Mobile Franka Panda + Parallel Gripper environment (omnidirectional X/Y + elevating Z + Yaw platform).

Mounts Franka Panda (with its pedestal) on a controllable mobile base platform
whose pose ``(x, y, z, yaw_deg)`` can be commanded smoothly via:
  - ``lfo-move-dx``   (meters along +X / -X)
  - ``lfo-move-dy``   (meters along +Y / -Y)
  - ``lfo-move-dz``   (meters along +Z / -Z, elevating lift platform)
  - ``lfo-rotate-dt`` (degrees, + = right/clockwise, - = left/counter-clockwise)

Built on top of ``SquarePegInHoleEnv`` so both mobile base locomotion and
precision peg-in-hole manipulation can be combined in the same scene.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from robosuite.utils.transform_utils import mat2quat, quat2mat

from peg_in_hole_env import SquarePegInHoleEnv


def _yaw_deg_to_quat_wxyz(yaw_deg: float) -> np.ndarray:
    half = math.radians(yaw_deg) * 0.5
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


class MobileFrankaEnv(SquarePegInHoleEnv):
    """Franka Panda on an omnidirectional (X, Y), elevating (Z), rotating (Yaw) mobile platform."""

    def __init__(
        self,
        init_base_offset: tuple[float, float, float] = (-0.25, 0.0, 0.0),
        init_yaw_deg: float = 0.0,
        **kwargs,
    ):
        self._init_base_offset = np.array(init_base_offset, dtype=np.float64)
        self._init_yaw_deg = float(init_yaw_deg)
        self.base_x = 0.0
        self.base_y = 0.0
        self.base_z = 0.0
        self.base_yaw_deg = 0.0  # standard right-handed CCW yaw in degrees (+dt_deg right = -yaw_deg)
        super().__init__(**kwargs)

    def _setup_references(self):
        super()._setup_references()
        self.robot_base_body_id = self.sim.model.body_name2id("robot0_base")
        self._default_base_pos = self.sim.model.body_pos[self.robot_base_body_id].copy()

    def _reset_internal(self):
        super()._reset_internal()
        start_pos = self._default_base_pos + self._init_base_offset
        self.base_x = float(start_pos[0])
        self.base_y = float(start_pos[1])
        self.base_z = float(start_pos[2])
        self.base_yaw_deg = float(self._init_yaw_deg)
        self._apply_base_pose()

    def _apply_base_pose(self) -> None:
        """Write current (x, y, z, yaw_deg) to MuJoCo ``robot0_base`` and sync OSC controller."""
        pos = np.array([self.base_x, self.base_y, self.base_z], dtype=np.float64)
        q_wxyz = _yaw_deg_to_quat_wxyz(self.base_yaw_deg)
        self.sim.model.body_pos[self.robot_base_body_id] = pos
        self.sim.model.body_quat[self.robot_base_body_id] = q_wxyz
        self.sim.forward()

        # Sync robosuite robot controller base pose so arm OSC control remains valid
        robot = self.robots[0]
        q_xyzw = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float64)
        rot_mat = quat2mat(q_xyzw)
        robot.base_pos = pos.copy()
        robot.base_ori = rot_mat
        if hasattr(robot, "controller") and robot.controller is not None:
            robot.controller.update_base_pose(pos, rot_mat)

    def get_base_pose_dict(self) -> dict[str, Any]:
        q_wxyz = _yaw_deg_to_quat_wxyz(self.base_yaw_deg)
        return {
            "x": float(self.base_x),
            "y": float(self.base_y),
            "z": float(self.base_z),
            "yaw_deg": float(self.base_yaw_deg),
            "pose": {
                "position": {"x": float(self.base_x), "y": float(self.base_y), "z": float(self.base_z)},
                "rotation": {"w": float(q_wxyz[0]), "x": float(q_wxyz[1]), "y": float(q_wxyz[2]), "z": float(q_wxyz[3])},
            },
        }


# Named robot alias
BellevueEnv = MobileFrankaEnv
