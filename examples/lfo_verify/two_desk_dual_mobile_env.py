"""MuJoCo / robosuite Two-Desk Dual-Mobile Franka + Robotis HX5-D20 Environment.

Scene layout (both robots initially face +X, side-by-side behind the two desks):
  - Right Desk (y = -0.50 m): 50 cm x 50 cm, height 50 cm (top z = 0.50 m)
      -> Blue square peg (45 x 45 x 240 mm by default) LYING HORIZONTALLY at desk center.
  - Left Desk  (y = +0.50 m): 50 cm x 50 cm, height 50 cm (top z = 0.50 m)
      -> Gray square box with central square hole (46 x 46 x 60 mm by default) at desk center.
  - Desk center-to-center distance: 1.00 m along Y.
  - Mobile Robot 0 (robot0): Mobile Base 0 + Franka Panda Arm 0 + 20-DOF Robotis HX5-D20 Hand 0
      -> starts near Right Desk at (-0.82, -0.42, 0.24), facing +X.
  - Mobile Robot 1 (robot1): Mobile Base 1 + Franka Panda Arm 1 + 20-DOF Robotis HX5-D20 Hand 1
      -> starts near Left Desk at (-0.82, +0.42, 0.24), facing +X.
"""

from __future__ import annotations

import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from robosuite.controllers import load_controller_config
from robosuite.environments.manipulation.two_arm_env import TwoArmEnv
from robosuite.models.arenas import EmptyArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.transform_utils import quat2mat

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robotis_hx5_gripper  # noqa: E402, F401


def _yaw_deg_to_quat_wxyz(yaw_deg: float) -> np.ndarray:
    half = math.radians(yaw_deg) * 0.5
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


class TwoDeskDualMobilePegEnv(TwoArmEnv):
    """Two 50x50x50 cm desks + 2 Mobile Bases + 2 Franka Arms + 2 Robotis HX5-D20 Hands."""

    def __init__(
        self,
        desk_distance_m: float = 1.00,
        init_base_pos_0: tuple[float, float, float] = (-0.82, -0.42, 0.24),
        init_yaw_deg_0: float = 0.0,
        init_base_pos_1: tuple[float, float, float] = (-0.82, +0.42, 0.24),
        init_yaw_deg_1: float = 0.0,
        peg_width_m: float = 0.045,
        peg_length_m: float = 0.240,
        peg_density: float = 90.0,
        hole_clearance_m: float = 0.001,
        box_outer_m: float | None = None,
        box_offset_xy: tuple[float, float] = (0.0, 0.0),
        box_yaw_deg: float = 0.0,
        gripper_types: str | list[str] | tuple[str, str] = ("RobotisHX5Gripper", "RobotisHX5LeftGripper"),
        **kwargs,
    ):
        self.desk_size_xy = 0.50       # 50 cm x 50 cm
        self.desk_height = 0.50        # 50 cm tall
        self.desk_top_thick = 0.04     # 4 cm tabletop slab
        self.desk_distance_m = float(desk_distance_m)

        # Robots face +X -> RIGHT desk is -Y, LEFT desk is +Y
        self.right_desk_xy = np.array([0.00, -self.desk_distance_m / 2.0], dtype=np.float64)
        self.left_desk_xy = np.array([0.00, +self.desk_distance_m / 2.0], dtype=np.float64)
        self.box_center_xy = self.left_desk_xy + np.array(box_offset_xy, dtype=np.float64)
        self.box_yaw_deg = float(box_yaw_deg)

        # Square peg (default 45 x 45 x 240 mm for HX5-D20)
        self.peg_width_m = float(peg_width_m)
        self.peg_length_m = float(peg_length_m)
        self.peg_density = float(peg_density)
        self.peg_half_size = np.array(
            [self.peg_width_m / 2.0, self.peg_width_m / 2.0, self.peg_length_m / 2.0],
            dtype=np.float64,
        )

        # Holed box on Left Desk: central (peg_width + hole_clearance) x 60 mm hole
        self.hole_clearance_m = float(hole_clearance_m)
        self.hole_width_m = self.peg_width_m + self.hole_clearance_m
        self.box_outer_m = float(box_outer_m) if box_outer_m is not None else max(0.140, self.hole_width_m + 0.110)
        self.box_height_m = 0.070
        self.floor_thick_m = 0.010
        self.hole_depth_m = self.box_height_m - self.floor_thick_m  # 60.0 mm

        self._init_base_poses = [
            np.array([init_base_pos_0[0], init_base_pos_0[1], init_base_pos_0[2], init_yaw_deg_0], dtype=np.float64),
            np.array([init_base_pos_1[0], init_base_pos_1[1], init_base_pos_1[2], init_yaw_deg_1], dtype=np.float64),
        ]
        self.base_poses = [p.copy() for p in self._init_base_poses]
        self._substep_base_deltas = np.zeros((2, 4), dtype=np.float64)

        if isinstance(gripper_types, str):
            g_types = [gripper_types, gripper_types]
        else:
            g_types = list(gripper_types)

        kwargs.setdefault("env_configuration", "single-arm-parallel")
        super().__init__(robots=["Panda", "Panda"], gripper_types=g_types, **kwargs)

    def reward(self, action=None) -> float:
        return 1.0 if self.is_peg_seated() else 0.0

    def is_peg_seated(self) -> bool:
        p = self.get_peg_pos()
        peg_R = self.sim.data.body_xmat[self.peg_body_id].reshape(3, 3)
        ax = peg_R[:, 2] if peg_R[2, 2] >= 0.0 else -peg_R[:, 2]
        tip = p - ax * self.peg_half_size[2]
        dx = abs(tip[0] - self.box_center_xy[0])
        dy = abs(tip[1] - self.box_center_xy[1])
        tilt_deg = float(np.degrees(np.arccos(np.clip(ax[2], -1.0, 1.0))))
        expected_z = self.desk_height + self.floor_thick_m + self.peg_half_size[2]
        return (dx < 0.004) and (dy < 0.004) and (tilt_deg < 3.0) and (abs(p[2] - expected_z) < 0.006)

    def _build_desk_specs(self, prefix: str, center_xy: np.ndarray) -> list[tuple[str, list[float], list[float], list[float]]]:
        """Return (name, half_size, world_pos, rgba) for a 50x50x50 cm desk (top + 4 legs)."""
        cx, cy = float(center_xy[0]), float(center_xy[1])
        half_xy = self.desk_size_xy / 2.0
        top_hz = self.desk_top_thick / 2.0
        leg_h = self.desk_height - self.desk_top_thick
        leg_hz = leg_h / 2.0
        leg_r = 0.020
        leg_off = half_xy - 0.035

        top_rgba = [0.92, 0.90, 0.86, 1.0]
        leg_rgba = [0.35, 0.36, 0.38, 1.0]

        specs = [
            (f"{prefix}_top", [half_xy, half_xy, top_hz], [cx, cy, self.desk_height - top_hz], top_rgba),
            (f"{prefix}_leg_pp", [leg_r, leg_r, leg_hz], [cx + leg_off, cy + leg_off, leg_hz], leg_rgba),
            (f"{prefix}_leg_pm", [leg_r, leg_r, leg_hz], [cx + leg_off, cy - leg_off, leg_hz], leg_rgba),
            (f"{prefix}_leg_mp", [leg_r, leg_r, leg_hz], [cx - leg_off, cy + leg_off, leg_hz], leg_rgba),
            (f"{prefix}_leg_mm", [leg_r, leg_r, leg_hz], [cx - leg_off, cy - leg_off, leg_hz], leg_rgba),
        ]
        return specs

    def _load_model(self):
        super()._load_model()
        for idx in range(2):
            self.robots[idx].robot_model.set_base_xpos(self._init_base_poses[idx][:3].tolist())

        mujoco_arena = EmptyArena()
        mujoco_arena.set_origin([0, 0, 0])

        # Wide overview cameras framing both desks and both mobile Franka + HX5-D20 units
        mujoco_arena.set_camera(
            camera_name="wide_front",
            pos=[1.55, 0.0, 1.40],
            quat=[0.6124, 0.3536, 0.3536, 0.6124],  # looking from +X toward -X, pitched down 30 deg
        )
        mujoco_arena.set_camera(
            camera_name="wide_top",
            pos=[-0.25, 0.0, 2.45],
            quat=[0.7071, 0.0, 0.0, -0.7071],  # overhead view: +X down, +Y left, -Y right
        )
        mujoco_arena.set_camera(
            camera_name="wide_side",
            pos=[-0.25, -1.95, 1.20],
            quat=[0.8660, 0.5000, 0.0, 0.0],  # side view from -Y looking toward +Y
        )

        # Close-up orthogonal cameras at Left Desk for zero-oracle held-peg + hole visual servoing
        ly = float(self.left_desk_xy[1])
        mujoco_arena.set_camera(
            camera_name="left_front",
            pos=[0.55, ly, 0.68],
            quat=[0.5000, 0.5000, 0.5000, 0.5000],  # looking from +X toward -X (horizontal)
        )
        mujoco_arena.set_camera(
            camera_name="left_side",
            pos=[0.0, ly + 0.55, 0.68],
            quat=[0.0, 0.0, 0.7071, 0.7071],  # looking from +Y toward -Y (horizontal)
        )

        # Static geometry specs: Right Desk + Left Desk + Holed Box on Left Desk
        self._static_specs: list[tuple[str, list[float], list[float], list[float], list[float], np.ndarray]] = []
        q_ident = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        desk_friction = [0.5, 5e-3, 1e-4]
        for name, sz, pos, rgba in self._build_desk_specs("right_desk", self.right_desk_xy):
            self._static_specs.append((name, sz, pos, rgba, desk_friction, q_ident))
        for name, sz, pos, rgba in self._build_desk_specs("left_desk", self.left_desk_xy):
            self._static_specs.append((name, sz, pos, rgba, desk_friction, q_ident))

        # Holed box on Left Desk
        R = self.box_outer_m / 2.0
        h = self.hole_width_m / 2.0
        w_half = (R - h) / 2.0
        c_off = h + w_half
        wall_hz = self.hole_depth_m / 2.0
        floor_hz = self.floor_thick_m / 2.0
        bx, by = float(self.box_center_xy[0]), float(self.box_center_xy[1])
        lz = self.desk_height
        box_rgba = [0.76, 0.78, 0.82, 1.0]
        floor_rgba = [0.16, 0.17, 0.20, 1.0]
        wall_friction = [0.12, 0.005, 0.0001]
        yaw_rad = math.radians(self.box_yaw_deg)
        cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
        q_box = _yaw_deg_to_quat_wxyz(self.box_yaw_deg)

        def _rot_xy(ox: float, oy: float, z: float) -> list[float]:
            return [bx + cy * ox - sy * oy, by + sy * ox + cy * oy, z]

        box_parts_raw = [
            ("box_floor", [R, R, floor_hz], _rot_xy(0.0, 0.0, lz + floor_hz), floor_rgba),
            ("box_wall_nx", [w_half, R, wall_hz], _rot_xy(-c_off, 0.0, lz + self.floor_thick_m + wall_hz), box_rgba),
            ("box_wall_px", [w_half, R, wall_hz], _rot_xy(+c_off, 0.0, lz + self.floor_thick_m + wall_hz), box_rgba),
            ("box_wall_ny", [h, w_half, wall_hz], _rot_xy(0.0, -c_off, lz + self.floor_thick_m + wall_hz), box_rgba),
            ("box_wall_py", [h, w_half, wall_hz], _rot_xy(0.0, +c_off, lz + self.floor_thick_m + wall_hz), box_rgba),
        ]
        for name, sz, pos, rgba in box_parts_raw:
            self._static_specs.append((name, sz, pos, rgba, wall_friction, q_box))

        self.static_objects = [
            BoxObject(name=name, size=sz, rgba=rgba, friction=fric, joints=None)
            for name, sz, _pos, rgba, fric, _q in self._static_specs
        ]

        # Blue square peg lying horizontally on Right Desk
        self.peg = BoxObject(
            name="square_peg",
            size=self.peg_half_size.tolist(),
            rgba=[0.18, 0.48, 0.88, 1.0],
            friction=[2.0, 0.15, 0.005],
            density=self.peg_density,
        )

        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[self.peg, *self.static_objects],
        )

    def _setup_references(self):
        super()._setup_references()
        self.robot_base_body_ids = [
            self.sim.model.body_name2id("robot0_base"),
            self.sim.model.body_name2id("robot1_base"),
        ]
        self.peg_body_id = self.sim.model.body_name2id(self.peg.root_body)
        self.peg_joint_name = self.peg.joints[0]
        self.static_body_ids = [
            self.sim.model.body_name2id(obj.root_body) for obj in self.static_objects
        ]

    def _reset_internal(self):
        super()._reset_internal()

        # Position static desks and holed box
        for bid, (_name, _sz, pos, _rgba, _fric, quat) in zip(self.static_body_ids, self._static_specs):
            self.sim.model.body_pos[bid] = np.array(pos, dtype=np.float64)
            self.sim.model.body_quat[bid] = quat

        # Place blue square peg LYING HORIZONTALLY along Y on Right Desk center
        rx, ry = float(self.right_desk_xy[0]), float(self.right_desk_xy[1])
        peg_pos = np.array([rx, ry, self.desk_height + self.peg_width_m / 2.0 + 0.0005], dtype=np.float64)
        peg_quat_wxyz = np.array([math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0], dtype=np.float64)
        self.sim.data.set_joint_qpos(self.peg_joint_name, np.concatenate([peg_pos, peg_quat_wxyz]))

        # Reset both mobile bases
        self.base_poses = [p.copy() for p in self._init_base_poses]
        self._substep_base_deltas[:] = 0.0
        for idx in range(2):
            self._apply_base_pose(idx)

    def _is_peg_clamped(self, robot_id: int = 0) -> bool:
        """True iff robot `robot_id`'s opposing fingers touch the peg."""
        prefix = f"gripper{robot_id}_"
        left_hit = False
        right_hit = False
        thumb_hit = False
        finger_hit = False
        thumb_bodies = {
            f"{prefix}finger_r_link1",
            f"{prefix}finger_r_link2",
            f"{prefix}finger_r_link3",
            f"{prefix}finger_r_link4",
            f"{prefix}finger_end_r_link1",
            f"{prefix}finger_l_link1",
            f"{prefix}finger_l_link2",
            f"{prefix}finger_l_link3",
            f"{prefix}finger_l_link4",
            f"{prefix}finger_end_l_link1",
        }
        for i in range(self.sim.data.ncon):
            c = self.sim.data.contact[i]
            b1 = self.sim.model.body_id2name(self.sim.model.geom_bodyid[c.geom1]) or ""
            b2 = self.sim.model.body_id2name(self.sim.model.geom_bodyid[c.geom2]) or ""
            pair = {b1, b2}
            if self.peg.root_body in pair:
                other = b2 if b1 == self.peg.root_body else b1
                if not other.startswith(prefix):
                    continue
                if "leftfinger" in other:
                    left_hit = True
                if "rightfinger" in other:
                    right_hit = True
                if other in thumb_bodies:
                    thumb_hit = True
                elif (
                    f"{prefix}finger_r_link" in other
                    or f"{prefix}finger_end_r_link" in other
                    or f"{prefix}finger_l_link" in other
                    or f"{prefix}finger_end_l_link" in other
                ):
                    finger_hit = True
        return (left_hit and right_hit) or (thumb_hit and finger_hit)

    def _pre_action(self, action, policy_step=False):
        for idx in range(2):
            delta = self._substep_base_deltas[idx]
            if np.any(delta != 0.0):
                dx, dy, dz, dyaw = (float(v) for v in delta)
                clamped = self._is_peg_clamped(robot_id=idx)
                self.base_poses[idx][0] += dx
                self.base_poses[idx][1] += dy
                self.base_poses[idx][2] += dz
                self.base_poses[idx][3] += dyaw
                self._apply_base_pose(idx)
                ctrl = getattr(self.robots[idx], "controller", None)
                if ctrl is not None and getattr(ctrl, "goal_pos", None) is not None:
                    ctrl.goal_pos = ctrl.goal_pos + np.array([dx, dy, dz], dtype=np.float64)
                if clamped:
                    qpos = self.sim.data.get_joint_qpos(self.peg_joint_name).copy()
                    qpos[0] += dx
                    qpos[1] += dy
                    qpos[2] += dz
                    self.sim.data.set_joint_qpos(self.peg_joint_name, qpos)
                    self.sim.forward()
        super()._pre_action(action, policy_step=policy_step)

    def _apply_base_pose(self, robot_id: int) -> None:
        bx, by, bz, byaw = (float(v) for v in self.base_poses[robot_id])
        pos = np.array([bx, by, bz], dtype=np.float64)
        q_wxyz = _yaw_deg_to_quat_wxyz(byaw)
        self.sim.model.body_pos[self.robot_base_body_ids[robot_id]] = pos
        self.sim.model.body_quat[self.robot_base_body_ids[robot_id]] = q_wxyz
        self.sim.forward()

        robot = self.robots[robot_id]
        q_xyzw = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float64)
        rot_mat = quat2mat(q_xyzw)
        robot.base_pos = pos.copy()
        robot.base_ori = rot_mat
        if hasattr(robot, "controller") and robot.controller is not None:
            robot.controller.update_base_pose(pos, rot_mat)

    def get_peg_pos(self) -> np.ndarray:
        return np.asarray(self.sim.data.body_xpos[self.peg_body_id], dtype=np.float64).copy()

    def get_base_pose_dict(self, robot_id: int = 0) -> dict[str, Any]:
        bx, by, bz, byaw = (float(v) for v in self.base_poses[robot_id])
        q_wxyz = _yaw_deg_to_quat_wxyz(byaw)
        return {
            "robot_id": int(robot_id),
            "x": bx,
            "y": by,
            "z": bz,
            "yaw_deg": byaw,
            "pose": {
                "position": {"x": bx, "y": by, "z": bz},
                "rotation": {"w": float(q_wxyz[0]), "x": float(q_wxyz[1]), "y": float(q_wxyz[2]), "z": float(q_wxyz[3])},
            },
        }


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = repo / f"outputs/two_desk_dual_hx5_preview_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    c0 = load_controller_config(default_controller="OSC_POSE")
    c1 = load_controller_config(default_controller="OSC_POSE")
    for c in (c0, c1):
        c["kp"] = 260.0
        c["damping_ratio"] = 1.2

    env = TwoDeskDualMobilePegEnv(
        controller_configs=[c0, c1],
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["wide_front", "wide_top", "wide_side"],
        camera_heights=480,
        camera_widths=640,
        camera_depths=False,
        control_freq=20,
        horizon=1000,
    )
    try:
        obs = env.reset()
        rest_q = np.array([-0.01664124, 0.07485258, -0.01176343, -1.42680791, -0.01028490, 1.16893920, -2.39960431], dtype=np.float64)
        for idx in range(2):
            env.robots[idx].init_qpos = rest_q.copy()
            if hasattr(env.robots[idx].controller, "initial_joint"):
                env.robots[idx].controller.initial_joint = rest_q.copy()
            for j, val in enumerate(rest_q):
                jid = env.sim.model.joint_name2id(f"robot{idx}_joint{j + 1}")
                env.sim.data.qpos[env.sim.model.jnt_qposadr[jid]] = float(val)
        env.sim.forward()
        for idx in range(2):
            env.robots[idx].controller.update(force=True)
            env.robots[idx].controller.reset_goal()

        hand_open = robotis_hx5_gripper.compute_size_cal2_preshape((0.0225, 0.0225, 0.120))
        hand_close = hand_open.copy()
        hand_close[2] = 0.65
        hand_close[3] = 0.65
        for f in range(1, 5):
            hand_close[f * 4 + 1] = 0.70
            hand_close[f * 4 + 2] = 0.70
            hand_close[f * 4 + 3] = 0.65

        frames: list[np.ndarray] = []
        # Settle initial pose
        act_hold = np.concatenate([np.zeros(6), hand_open, np.zeros(6), hand_open])
        for _ in range(15):
            obs, _, _, _ = env.step(act_hold)

        imageio.imwrite(out_dir / "wide_front.png", obs["wide_front_image"][::-1])
        imageio.imwrite(out_dir / "wide_top.png", obs["wide_top_image"][::-1])
        imageio.imwrite(out_dir / "wide_side.png", obs["wide_side_image"][::-1])
        frames.append(obs["wide_front_image"][::-1].copy())

        # Short coordinated demo: move both bases forward (+X) + slightly adjust Z, then flex both 5-finger hands
        n_sub = int(round(env.control_timestep / env.model_timestep))
        n_move = 40
        env._substep_base_deltas[0] = [0.16 / (n_move * n_sub), 0.0, 0.10 / (n_move * n_sub), 0.0]
        env._substep_base_deltas[1] = [0.16 / (n_move * n_sub), 0.0, 0.10 / (n_move * n_sub), 0.0]
        for _ in range(n_move):
            obs, _, _, _ = env.step(act_hold)
            frames.append(obs["wide_front_image"][::-1].copy())
        env._substep_base_deltas[:] = 0.0

        # Flex both HX5-D20 hands (close -> open) while gently raising/lowering arms
        for k in range(30):
            alpha = k / 29.0
            hq = (1.0 - alpha) * hand_open + alpha * hand_close
            a0 = np.array([0.0, 0.0, 0.15, 0.0, 0.0, 0.0])
            a1 = np.array([0.0, 0.0, -0.10, 0.0, 0.0, 0.0])
            obs, _, _, _ = env.step(np.concatenate([a0, hq, a1, hq]))
            frames.append(obs["wide_front_image"][::-1].copy())

        for k in range(30):
            alpha = k / 29.0
            hq = (1.0 - alpha) * hand_close + alpha * hand_open
            a0 = np.array([0.0, 0.0, -0.15, 0.0, 0.0, 0.0])
            a1 = np.array([0.0, 0.0, 0.10, 0.0, 0.0, 0.0])
            obs, _, _, _ = env.step(np.concatenate([a0, hq, a1, hq]))
            frames.append(obs["wide_front_image"][::-1].copy())

        imageio.mimsave(out_dir / "run_video.mp4", frames, fps=20)
        imageio.imwrite(out_dir / "after_front.png", obs["wide_front_image"][::-1])

        print(f"[DUAL SCENE] Robots       : {len(env.robots)} (action_dim={env.action_dim})")
        print(f"[DUAL SCENE] Base 0 pose  : {env.get_base_pose_dict(0)['pose']['position']}")
        print(f"[DUAL SCENE] Base 1 pose  : {env.get_base_pose_dict(1)['pose']['position']}")
        print(f"[DUAL SCENE] Peg pos      : {env.get_peg_pos().round(4)}")
        print(f"[DUAL SCENE] Output dir   : {out_dir}")
        print(f"[DUAL SCENE] Video        : {out_dir / 'run_video.mp4'} ({len(frames)} frames)")
    finally:
        env.close()


if __name__ == "__main__":
    main()
