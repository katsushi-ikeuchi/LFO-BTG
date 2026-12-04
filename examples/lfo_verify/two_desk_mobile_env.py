"""Bellevue — MuJoCo / robosuite Two-Desk Mobile Franka + Parallel Gripper Peg-in-Hole Environment.

Scene layout (robot initially faces +X):
  - Right Desk (robot's right, y = -0.50 m): 50 cm x 50 cm, height 50 cm (top z = 0.50 m)
      -> Blue square peg (30 x 30 x 120 mm) LYING HORIZONTALLY at desk center.
  - Left Desk  (robot's left,  y = +0.50 m): 50 cm x 50 cm, height 50 cm (top z = 0.50 m)
      -> Gray square box (140 x 140 x 70 mm) with central 31 x 31 x 60 mm square hole
         (exact 1.0 mm clearance) at desk center.
  - Desk center-to-center distance: 1.00 m along Y.
  - Mobile Franka Panda: starts near the Right Desk at (x = -0.55, y = -0.50, z = 0.62),
    facing +X, controllable via lfo-move-dx / dy / dz and lfo-rotate-dt.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from robosuite.controllers import load_controller_config
from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from robosuite.models.arenas import EmptyArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.transform_utils import quat2mat


def _yaw_deg_to_quat_wxyz(yaw_deg: float) -> np.ndarray:
    half = math.radians(yaw_deg) * 0.5
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


class TwoDeskMobilePegEnv(SingleArmEnv):
    """Two 50x50x50 cm desks (1.0 m apart) + Mobile Franka + Horizontal Peg + Holed Box."""

    def __init__(
        self,
        desk_distance_m: float = 1.00,
        init_base_pos: tuple[float, float, float] = (-0.55, -0.50, 0.62),
        init_yaw_deg: float = 0.0,
        peg_width_m: float = 0.030,
        peg_length_m: float = 0.120,
        hole_clearance_m: float = 0.001,
        box_outer_m: float | None = None,
        box_offset_xy: tuple[float, float] = (0.0, 0.0),
        box_yaw_deg: float = 0.0,
        **kwargs,
    ):
        self.desk_size_xy = 0.50       # 50 cm x 50 cm
        self.desk_height = 0.50        # 50 cm tall
        self.desk_top_thick = 0.04     # 4 cm tabletop slab
        self.desk_distance_m = float(desk_distance_m)

        # Robot faces +X -> robot's RIGHT is -Y, robot's LEFT is +Y
        self.right_desk_xy = np.array([0.00, -self.desk_distance_m / 2.0], dtype=np.float64)
        self.left_desk_xy = np.array([0.00, +self.desk_distance_m / 2.0], dtype=np.float64)
        self.box_center_xy = self.left_desk_xy + np.array(box_offset_xy, dtype=np.float64)
        self.box_yaw_deg = float(box_yaw_deg)

        # Square peg (default 30 x 30 x 120 mm; HX5 uses 45 x 45 x 240 mm)
        self.peg_width_m = float(peg_width_m)
        self.peg_length_m = float(peg_length_m)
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

        self._init_base_pos = np.array(init_base_pos, dtype=np.float64)
        self._init_yaw_deg = float(init_yaw_deg)
        self.base_x, self.base_y, self.base_z = map(float, self._init_base_pos)
        self.base_yaw_deg = float(self._init_yaw_deg)
        self._substep_base_delta = np.zeros(4, dtype=np.float64)

        super().__init__(robots="Panda", **kwargs)

    def reward(self, action=None) -> float:
        return 1.0 if self.is_peg_seated() else 0.0

    def is_peg_seated(self) -> bool:
        p = self.get_peg_pos()
        dx = abs(p[0] - self.box_center_xy[0])
        dy = abs(p[1] - self.box_center_xy[1])
        expected_z = self.desk_height + self.floor_thick_m + self.peg_half_size[2]
        return (dx < 0.004) and (dy < 0.004) and (abs(p[2] - expected_z) < 0.006)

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
        self.robots[0].robot_model.set_base_xpos(self._init_base_pos.tolist())

        mujoco_arena = EmptyArena()
        mujoco_arena.set_origin([0, 0, 0])

        # Add wide overview cameras framing both desks (1.0 m apart) and the mobile Franka
        mujoco_arena.set_camera(
            camera_name="wide_front",
            pos=[1.45, 0.0, 1.35],
            quat=[0.6124, 0.3536, 0.3536, 0.6124],  # looking from +X toward -X, pitched down 30 deg
        )
        mujoco_arena.set_camera(
            camera_name="wide_top",
            pos=[-0.15, 0.0, 2.35],
            quat=[0.7071, 0.0, 0.0, -0.7071],  # overhead view: +X down, +Y left, -Y right
        )
        mujoco_arena.set_camera(
            camera_name="wide_side",
            pos=[0.0, -1.75, 1.15],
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
        # Each tuple: (name, half_size, world_pos, rgba, friction, quat_wxyz)
        self._static_specs: list[tuple[str, list[float], list[float], list[float], list[float], np.ndarray]] = []
        q_ident = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        desk_friction = [0.5, 5e-3, 1e-4]
        for name, sz, pos, rgba in self._build_desk_specs("right_desk", self.right_desk_xy):
            self._static_specs.append((name, sz, pos, rgba, desk_friction, q_ident))
        for name, sz, pos, rgba in self._build_desk_specs("left_desk", self.left_desk_xy):
            self._static_specs.append((name, sz, pos, rgba, desk_friction, q_ident))

        # Holed box on Left Desk (supports optional XY offset & yaw rotation)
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

        # Blue square peg (30 x 30 x 120 mm) lying horizontally on Right Desk
        self.peg = BoxObject(
            name="square_peg",
            size=self.peg_half_size.tolist(),
            rgba=[0.18, 0.48, 0.88, 1.0],
            friction=[2.0, 0.15, 0.005],
            density=450.0,
        )

        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[self.peg, *self.static_objects],
        )

    def _setup_references(self):
        super()._setup_references()
        self.robot_base_body_id = self.sim.model.body_name2id("robot0_base")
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
        # Rotate +90 deg about X: local Z (120 mm length) aligns with world Y, local X/Y (30 mm) lie in X/Z
        rx, ry = float(self.right_desk_xy[0]), float(self.right_desk_xy[1])
        peg_pos = np.array([rx, ry, self.desk_height + self.peg_width_m / 2.0 + 0.0005], dtype=np.float64)
        peg_quat_wxyz = np.array([math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0], dtype=np.float64)
        self.sim.data.set_joint_qpos(self.peg_joint_name, np.concatenate([peg_pos, peg_quat_wxyz]))

        # Set initial mobile base pose near Right Desk
        self.base_x, self.base_y, self.base_z = map(float, self._init_base_pos)
        self.base_yaw_deg = float(self._init_yaw_deg)
        self._substep_base_delta[:] = 0.0
        self._apply_base_pose()

    def _is_peg_clamped(self) -> bool:
        """True iff opposing fingers (Panda left+right OR HX5 thumb+fingers) touch the peg."""
        left_hit = False
        right_hit = False
        thumb_hit = False
        finger_hit = False
        thumb_tokens = ("finger_r_link1", "finger_r_link2", "finger_r_link3", "finger_r_link4", "finger_end_r_link1")
        for i in range(self.sim.data.ncon):
            c = self.sim.data.contact[i]
            b1 = self.sim.model.body_id2name(self.sim.model.geom_bodyid[c.geom1]) or ""
            b2 = self.sim.model.body_id2name(self.sim.model.geom_bodyid[c.geom2]) or ""
            pair = {b1, b2}
            if self.peg.root_body in pair:
                other = b2 if b1 == self.peg.root_body else b1
                if "leftfinger" in other:
                    left_hit = True
                if "rightfinger" in other:
                    right_hit = True
                if any(tok in other for tok in thumb_tokens):
                    thumb_hit = True
                elif "finger_r_link" in other or "finger_end_r_link" in other:
                    finger_hit = True
        return (left_hit and right_hit) or (thumb_hit and finger_hit)

    def _pre_action(self, action, policy_step=False):
        if np.any(self._substep_base_delta != 0.0):
            dx, dy, dz, dyaw = (float(v) for v in self._substep_base_delta)
            clamped = self._is_peg_clamped()
            self.base_x += dx
            self.base_y += dy
            self.base_z += dz
            self.base_yaw_deg += dyaw
            self._apply_base_pose()
            ctrl = getattr(self.robots[0], "controller", None)
            if ctrl is not None and getattr(ctrl, "goal_pos", None) is not None:
                ctrl.goal_pos = ctrl.goal_pos + np.array([dx, dy, dz], dtype=np.float64)
            if clamped:
                # Compensate for kinematic base (no slide joints -> cvel=0) so a
                # physically clamped object co-moves smoothly without teleport shear.
                qpos = self.sim.data.get_joint_qpos(self.peg_joint_name).copy()
                qpos[0] += dx
                qpos[1] += dy
                qpos[2] += dz
                self.sim.data.set_joint_qpos(self.peg_joint_name, qpos)
                self.sim.forward()
        super()._pre_action(action, policy_step=policy_step)

    def _apply_base_pose(self) -> None:
        pos = np.array([self.base_x, self.base_y, self.base_z], dtype=np.float64)
        q_wxyz = _yaw_deg_to_quat_wxyz(self.base_yaw_deg)
        self.sim.model.body_pos[self.robot_base_body_id] = pos
        self.sim.model.body_quat[self.robot_base_body_id] = q_wxyz
        self.sim.forward()

        robot = self.robots[0]
        q_xyzw = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float64)
        rot_mat = quat2mat(q_xyzw)
        robot.base_pos = pos.copy()
        robot.base_ori = rot_mat
        if hasattr(robot, "controller") and robot.controller is not None:
            robot.controller.update_base_pose(pos, rot_mat)

    def get_peg_pos(self) -> np.ndarray:
        return np.asarray(self.sim.data.body_xpos[self.peg_body_id], dtype=np.float64).copy()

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


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "two_desk_preview"
    out_dir.mkdir(parents=True, exist_ok=True)

    ctrl = load_controller_config(default_controller="OSC_POSE")
    env = TwoDeskMobilePegEnv(
        controller_configs=ctrl,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["wide_front", "wide_top"],
        camera_heights=480,
        camera_widths=640,
        camera_depths=True,
        control_freq=20,
        horizon=500,
    )
    try:
        obs = env.reset()
        for _ in range(20):
            obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0], dtype=np.float64))

        print(f"[SCENE] Desk size       : {env.desk_size_xy*100:.0f} x {env.desk_size_xy*100:.0f} cm, height = {env.desk_height*100:.0f} cm")
        print(f"[SCENE] Desk spacing    : {env.desk_distance_m:.2f} m (Right y={env.right_desk_xy[1]:+.2f} m, Left y={env.left_desk_xy[1]:+.2f} m)")
        print(f"[SCENE] Robot base pose : ({env.base_x:.2f}, {env.base_y:.2f}, {env.base_z:.2f}), yaw={env.base_yaw_deg:.1f} deg")
        print(f"[SCENE] Horizontal peg  : {env.get_peg_pos().round(4)} (30 x 30 x 120 mm lying flat on Right Desk)")
        print(f"[SCENE] Holed box center: ({env.left_desk_xy[0]:.2f}, {env.left_desk_xy[1]:.2f}, {env.desk_height + env.box_height_m:.2f}) (31 x 31 x 60 mm hole on Left Desk)")

        imageio.imwrite(out_dir / "wide_front.png", obs["wide_front_image"][::-1])
        imageio.imwrite(out_dir / "wide_top.png", obs["wide_top_image"][::-1])
        print(f"[IMG] Saved {out_dir / 'wide_front.png'} and {out_dir / 'wide_top.png'}")
    finally:
        env.close()


if __name__ == "__main__":
    main()


# Named robot alias
BellevueTwoDeskEnv = TwoDeskMobilePegEnv
