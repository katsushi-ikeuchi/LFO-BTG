"""Redmond (NEXTAGE upper + SEED-Noid wheeled base + L/R HX5-D20) Rope-Tying Environment.

Builds a physically self-colliding articulated rope (32 capsule segments connected by
ball joints) laid horizontally on the folding table in front of Redmond, with:
  - Exact Redmond embodiment (NEXTAGE torso, SEED-Noid 4-wheel mobile lifter,
    shoulder_half_y=0.29 m, mirrored L/R 20-DOF Robotis HX5-D20 hands)
  - Onboard 3 RGB-D cameras (`head_cam`, `gripper0_gripper_cam`, `gripper1_gripper_cam`)
    plus external `wide_front` & `top_view` cameras
  - Real MuJoCo `<connect>` equality constraints (toggled via `sim.data.eq_active`)
    so either HX5-D20 hand can physically pinch any segment along the rope while
    preserving full self-collision and knot-tightening physics.
"""

from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from robosuite.environments.manipulation.two_arm_env import TwoArmEnv
from robosuite.models.arenas import EmptyArena
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.transform_utils import quat2mat

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robotis_hx5_gripper  # noqa: E402, F401


def _yaw_deg_to_quat_wxyz(yaw_deg: float) -> np.ndarray:
    half = math.radians(float(yaw_deg)) * 0.5
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


class RedmondRopeEnv(TwoArmEnv):
    """Redmond dual-arm wheeled humanoid with a self-colliding rope on a folding table."""

    def __init__(
        self,
        init_base_pos: tuple[float, float, float] = (-0.58, 0.00, 0.32),
        init_yaw_deg: float = 0.0,
        shoulder_half_y: float = 0.29,
        table_center_xy: tuple[float, float] = (0.12, 0.00),
        table_size_xy: tuple[float, float] = (0.76, 1.05),
        table_height: float = 0.50,
        rope_length: float = 0.78,
        rope_n_segments: int = 36,
        rope_radius: float = 0.0085,
        rope_x: float = 0.12,
        **kwargs: Any,
    ) -> None:
        self.shoulder_half_y = float(shoulder_half_y)
        self.table_center_xy = np.asarray(table_center_xy, dtype=np.float64)
        self.table_size_xy = np.asarray(table_size_xy, dtype=np.float64)
        self.table_height = float(table_height)
        self.table_top_thick = 0.04

        self.rope_length = float(rope_length)
        self.rope_n_segments = int(rope_n_segments)
        self.rope_radius = float(rope_radius)
        self.rope_x = float(rope_x)
        self.rope_seg_len = self.rope_length / float(self.rope_n_segments)

        self._init_base_pose = np.array(
            [init_base_pos[0], init_base_pos[1], init_base_pos[2], init_yaw_deg],
            dtype=np.float64,
        )
        self.base_pose = self._init_base_pose.copy()
        self._substep_base_delta = np.zeros(4, dtype=np.float64)

        self._rope_body_ids: np.ndarray = np.zeros(0, dtype=np.int32)
        self._grasp_eq_ids: dict[tuple[int, int], int] = {}
        self._active_grasp: list[int | None] = [None, None]

        kwargs.setdefault("robots", ["Panda", "Panda"])
        kwargs.setdefault("gripper_types", ("RobotisHX5Gripper", "RobotisHX5LeftGripper"))
        kwargs.setdefault("env_configuration", "single-arm-opposed")
        super().__init__(**kwargs)

    def reward(self, action: np.ndarray | None = None) -> float:
        return 0.0

    def get_rope_positions(self) -> np.ndarray:
        """Return (N, 3) world positions of all rope segment centers."""
        return np.asarray(self.sim.data.xpos[self._rope_body_ids], dtype=np.float64).copy()

    def engage_rope_pinch(self, arm_id: int, pinch_point_world: np.ndarray) -> int:
        """Physically bind the nearest rope segment to arm `arm_id`'s EEF via MuJoCo <connect>."""
        rid = int(arm_id)
        self.release_rope_pinch(rid)
        pts = self.get_rope_positions()
        pp = np.asarray(pinch_point_world, dtype=np.float64).reshape(1, 3)
        seg_idx = int(np.argmin(np.linalg.norm(pts - pp, axis=1)))
        eq_id = self._grasp_eq_ids[(rid, seg_idx)]

        # Compute exact anchor of the rope segment center in body1 (robot_model.eef_name) frame
        eef_bid = int(self.sim.model.body_name2id(self.robots[rid].robot_model.eef_name))
        eef_pos = np.asarray(self.sim.data.xpos[eef_bid], dtype=np.float64)
        eef_mat = np.asarray(self.sim.data.xmat[eef_bid], dtype=np.float64).reshape(3, 3)
        seg_pos = pts[seg_idx]
        anchor_in_eef = eef_mat.T @ (seg_pos - eef_pos)

        # In MuJoCo <connect>, eq_data[0:3] is anchor in body1 (eef_bid)
        self.sim.model.eq_data[eq_id, 0:3] = anchor_in_eef
        self.sim.data.eq_active[eq_id] = 1
        self._active_grasp[rid] = seg_idx
        self.sim.forward()
        return seg_idx

    def release_rope_pinch(self, arm_id: int) -> None:
        rid = int(arm_id)
        prev = self._active_grasp[rid]
        if prev is not None:
            eq_id = self._grasp_eq_ids[(rid, prev)]
            self.sim.data.eq_active[eq_id] = 0
            self._active_grasp[rid] = None
            self.sim.forward()

    def _add_redmond_humanoid_visuals(self, wb: ET.Element) -> None:
        """Add Redmond's NEXTAGE upper body + SEED-Noid wheeled lifter visual geometry."""
        c_white = "0.91 0.92 0.94 1"
        c_dark = "0.18 0.20 0.23 1"
        c_gray = "0.34 0.37 0.41 1"
        c_orange = "0.96 0.44 0.05 1"
        c_cyan = "0.08 0.54 0.72 1"
        c_wheel = "0.12 0.12 0.14 1"
        c_silver = "0.74 0.77 0.80 1"

        def _g(parent: ET.Element, name: str, gtype: str, pos: str, size: str, rgba: str, quat: str | None = None) -> None:
            attr = {
                "name": name,
                "type": gtype,
                "pos": pos,
                "size": size,
                "rgba": rgba,
                "group": "1",
                "contype": "0",
                "conaffinity": "0",
            }
            if quat is not None:
                attr["quat"] = quat
            ET.SubElement(parent, "geom", attr)

        bx, by, bz, _ = (float(v) for v in self._init_base_pose)
        q_wy = "0.707107 0.707107 0 0"

        lb = ET.SubElement(wb, "body", {"name": "seednoid_base", "pos": f"{bx:.4f} {by:.4f} 0.0000"})
        _g(lb, "sn_chassis_main", "box", "0 0 0.115", "0.26 0.21 0.065", c_gray)
        _g(lb, "sn_chassis_top", "box", "0 0 0.185", "0.24 0.19 0.012", c_dark)
        _g(lb, "sn_bumper_f", "box", "0.268 0 0.095", "0.016 0.195 0.032", c_cyan)
        _g(lb, "sn_bumper_r", "box", "-0.268 0 0.095", "0.016 0.195 0.032", c_dark)
        for tag, wx, wy in [("fl", 0.18, 0.225), ("fr", 0.18, -0.225), ("rl", -0.18, 0.225), ("rr", -0.18, -0.225)]:
            _g(lb, f"sn_wheel_{tag}", "cylinder", f"{wx} {wy} 0.065", "0.065 0.026", c_wheel, quat=q_wy)
            _g(lb, f"sn_hub_{tag}", "cylinder", f"{wx} {wy + (0.028 if wy > 0 else -0.028):.3f} 0.065", "0.030 0.006", c_cyan, quat=q_wy)
        _g(lb, "sn_lower_col", "box", "-0.02 0 0.45", "0.072 0.088 0.27", c_dark)
        _g(lb, "sn_lower_side_l", "box", "-0.02 0.092 0.45", "0.064 0.010 0.26", c_white)
        _g(lb, "sn_lower_side_r", "box", "-0.02 -0.092 0.45", "0.064 0.010 0.26", c_white)
        _g(lb, "sn_lower_collar", "box", "-0.02 0 0.225", "0.105 0.115 0.038", c_cyan)

        tb = ET.SubElement(wb, "body", {"name": "nextage_torso", "pos": f"{bx:.4f} {by:.4f} {bz:.4f}"})
        _g(tb, "sn_upper_core", "box", "-0.02 0 -0.02", "0.048 0.056 0.28", c_dark)
        _g(tb, "sn_upper_shell_l", "box", "-0.02 0.066 -0.02", "0.056 0.014 0.27", c_white)
        _g(tb, "sn_upper_shell_r", "box", "-0.02 -0.066 -0.02", "0.056 0.014 0.27", c_white)
        _g(tb, "sn_upper_trim_l", "box", "-0.02 0.074 -0.18", "0.058 0.008 0.028", c_cyan)
        _g(tb, "sn_upper_trim_r", "box", "-0.02 -0.074 -0.18", "0.058 0.008 0.028", c_cyan)
        _g(tb, "sn_waist_gear", "cylinder", "-0.01 0 0.265", "0.138 0.012", c_cyan)
        _g(tb, "sn_waist_plate", "cylinder", "-0.01 0 0.282", "0.130 0.010", c_silver)
        _g(tb, "nx_waist_cyl", "cylinder", "0 0 0.345", "0.076 0.062", c_dark)

        _g(tb, "nx_pelvis_block", "box", "0.01 0 0.315", "0.11 0.175 0.042", c_white)
        _g(tb, "nx_chest_main", "box", "0.02 0 0.445", "0.115 0.170 0.125", c_white)
        _g(tb, "nx_chest_front_trim", "box", "0.137 0 0.465", "0.008 0.110 0.080", c_white)
        _g(tb, "nx_chest_badge", "box", "0.144 0 0.505", "0.004 0.048 0.014", c_orange)
        _g(tb, "nx_chest_side_l", "box", "0.00 0.178 0.435", "0.095 0.028 0.095", c_gray)
        _g(tb, "nx_chest_side_r", "box", "0.00 -0.178 0.435", "0.095 0.028 0.095", c_gray)
        _g(tb, "nx_backpack", "box", "-0.135 0 0.460", "0.075 0.175 0.135", c_white)
        _g(tb, "nx_backpack_accent", "box", "-0.212 0 0.460", "0.006 0.135 0.095", c_gray)

        sy = self.shoulder_half_y
        for side, sgn in [("l", +1.0), ("r", -1.0)]:
            _g(tb, f"nx_sh_beam_{side}", "box", f"0.00 {sgn * (sy * 0.68):.3f} 0.365", f"0.072 {sy * 0.42:.3f} 0.068", c_gray)
            _g(tb, f"nx_sh_block_{side}", "box", f"0.01 {sgn * (sy - 0.01):.3f} 0.455", "0.085 0.068 0.090", c_gray)
            _g(tb, f"nx_sh_orange_top_{side}", "box", f"0.01 {sgn * (sy + 0.015):.3f} 0.558", "0.084 0.076 0.022", c_orange)
            _g(tb, f"nx_sh_orange_out_{side}", "box", f"0.01 {sgn * (sy + 0.085):.3f} 0.512", "0.076 0.018 0.055", c_orange)

        _g(tb, "nx_neck_base", "cylinder", "0.01 0 0.595", "0.046 0.028", c_dark)
        _g(tb, "nx_neck_post", "cylinder", "0.01 0 0.640", "0.036 0.038", c_gray)
        _g(tb, "nx_head_core", "box", "0.015 0 0.705", "0.065 0.062 0.058", c_dark)
        _g(tb, "nx_head_visor", "box", "0.082 0 0.710", "0.008 0.056 0.044", c_gray)
        _g(tb, "nx_eye_l", "cylinder", "0.090 0.036 0.715", "0.018 0.014", c_dark, quat="0.707107 0 0.707107 0")
        _g(tb, "nx_eye_r", "cylinder", "0.090 -0.036 0.715", "0.018 0.014", c_dark, quat="0.707107 0 0.707107 0")
        _g(tb, "nx_rgbd_mount", "box", "0.015 0 0.770", "0.022 0.030 0.025", c_gray)
        _g(tb, "nx_rgbd_bar", "box", "0.030 0 0.795", "0.026 0.105 0.020", c_dark)
        _g(tb, "nx_rgbd_lens", "box", "0.057 0 0.795", "0.003 0.086 0.012", "0.04 0.08 0.14 1")

        ET.SubElement(
            tb,
            "camera",
            {
                "name": "head_cam",
                "pos": "0.10 0.00 0.78",
                "xyaxes": "0 -1 0 0.68 0 0.73",
                "fovy": "68",
            },
        )

    def _add_rope_chain(self, wb: ET.Element) -> None:
        """Build a 32-segment self-colliding capsule rope laid horizontally (along Y) on the table."""
        n = self.rope_n_segments
        seg_l = self.rope_seg_len
        r = self.rope_radius
        y0 = -0.5 * self.rope_length + 0.5 * seg_l
        z0 = self.table_height + r + 0.001

        parent: ET.Element = wb
        for i in range(n):
            if i == 0:
                pos_str = f"{self.rope_x:.4f} {y0:.4f} {z0:.4f}"
            else:
                pos_str = f"0.0000 {seg_l:.4f} 0.0000"
            body = ET.SubElement(parent, "body", {"name": f"rope_seg_{i:02d}", "pos": pos_str})
            ET.SubElement(
                body,
                "inertial",
                {"pos": "0 0 0", "mass": "0.006", "diaginertia": "2e-6 1e-6 2e-6"},
            )
            if i == 0:
                ET.SubElement(body, "freejoint", {"name": "rope_root_jnt"})
            else:
                ET.SubElement(
                    body,
                    "joint",
                    {
                        "name": f"rope_jnt_{i:02d}",
                        "type": "ball",
                        "pos": f"0.0000 {-0.5 * seg_l:.4f} 0.0000",
                        "damping": "0.008",
                        "stiffness": "0.0015",
                        "armature": "0.0002",
                    },
                )
            # Distinct end-cap tint so right (-Y, gold) and left (+Y, teal) ends are easy to track
            if i <= 1:
                rgba = "0.95 0.72 0.12 1"
            elif i >= n - 2:
                rgba = "0.12 0.74 0.55 1"
            else:
                rgba = "0.86 0.24 0.16 1"
            # Collision capsule (table + rope self-collision: contype=2, conaffinity=2)
            ET.SubElement(
                body,
                "geom",
                {
                    "name": f"rope_geom_{i:02d}",
                    "type": "capsule",
                    "fromto": f"0 {-0.48 * seg_l:.4f} 0 0 {0.48 * seg_l:.4f} 0",
                    "size": f"{r:.4f}",
                    "mass": "0.006",
                    "rgba": rgba,
                    "group": "1",
                    "contype": "3",
                    "conaffinity": "3",
                    "friction": "1.6 0.01 0.001",
                    "condim": "4",
                    "solref": "0.015 1.2",
                    "solimp": "0.92 0.97 0.001",
                },
            )
            parent = body

    def _load_model(self) -> None:
        super()._load_model()
        bx, by, bz = float(self._init_base_pose[0]), float(self._init_base_pose[1]), float(self._init_base_pose[2])
        self.robots[0].robot_model.set_base_xpos([bx, by - self.shoulder_half_y, bz])
        self.robots[1].robot_model.set_base_xpos([bx, by + self.shoulder_half_y, bz])

        arena = EmptyArena()
        arena.set_origin([0.0, 0.0, 0.0])
        wb = arena.worldbody

        ET.SubElement(wb, "light", {"pos": "0.2 0.0 2.6", "dir": "0 0 -1", "diffuse": "0.85 0.85 0.85"})

        # Folding table
        tx, ty = float(self.table_center_xy[0]), float(self.table_center_xy[1])
        hx, hy = float(self.table_size_xy[0]) / 2.0, float(self.table_size_xy[1]) / 2.0
        thz = self.table_top_thick / 2.0
        leg_h = self.table_height - self.table_top_thick
        tbl_body = ET.SubElement(wb, "body", {"name": "folding_table", "pos": "0 0 0"})
        ET.SubElement(
            tbl_body,
            "geom",
            {
                "name": "folding_table_top_col",
                "type": "box",
                "size": f"{hx:.4f} {hy:.4f} {thz:.4f}",
                "pos": f"{tx:.4f} {ty:.4f} {self.table_height - thz:.4f}",
                "rgba": "0.90 0.88 0.84 1",
                "group": "0",
                "contype": "3",
                "conaffinity": "3",
                "friction": "1.0 0.005 0.0001",
            },
        )
        ET.SubElement(
            tbl_body,
            "geom",
            {
                "name": "folding_table_top_vis",
                "type": "box",
                "size": f"{hx:.4f} {hy:.4f} {thz:.4f}",
                "pos": f"{tx:.4f} {ty:.4f} {self.table_height - thz - 0.002:.4f}",
                "rgba": "0.92 0.90 0.86 1",
                "group": "1",
                "contype": "0",
                "conaffinity": "0",
            },
        )
        for li, (sx, sy_s) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
            ET.SubElement(
                tbl_body,
                "geom",
                {
                    "name": f"folding_table_leg_{li}",
                    "type": "box",
                    "size": f"0.024 0.024 {leg_h / 2.0:.4f}",
                    "pos": f"{tx + sx * (hx - 0.04):.4f} {ty + sy_s * (hy - 0.04):.4f} {leg_h / 2.0:.4f}",
                    "rgba": "0.26 0.28 0.30 1",
                    "group": "1",
                    "contype": "0",
                    "conaffinity": "0",
                },
            )

        self._add_rope_chain(wb)
        self._add_redmond_humanoid_visuals(wb)

        # Pre-allocate inactive <connect> equality constraints for physical fingertip rope grasps
        eq_el = arena.root.find("equality")
        if eq_el is None:
            eq_el = ET.SubElement(arena.root, "equality")
        for rid in range(2):
            eef_body = self.robots[rid].robot_model.eef_name
            for i in range(self.rope_n_segments):
                ET.SubElement(
                    eq_el,
                    "connect",
                    {
                        "name": f"grasp_r{rid}_seg{i:02d}",
                        "body1": eef_body,
                        "body2": f"rope_seg_{i:02d}",
                        "anchor": "0 0 0",
                        "active": "false",
                        "solref": "0.015 1.0",
                        "solimp": "0.92 0.97 0.001",
                    },
                )

        # Visualization cameras
        arena.set_camera(
            camera_name="wide_front",
            pos=[1.85, 0.00, 1.52],
            quat=[0.579, 0.406, 0.406, 0.579],
        )
        arena.set_camera(
            camera_name="top_view",
            pos=[0.06, 0.00, 1.85],
            quat=[0.7071, 0.0, 0.0, 0.7071],
        )

        self.model = ManipulationTask(
            mujoco_arena=arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[],
        )

    def _setup_references(self) -> None:
        super()._setup_references()
        self.robot_base_body_ids = [
            self.sim.model.body_name2id(self.robots[0].robot_model.root_body),
            self.sim.model.body_name2id(self.robots[1].robot_model.root_body),
        ]
        self.seednoid_base_id = self.sim.model.body_name2id("seednoid_base")
        self.nextage_torso_id = self.sim.model.body_name2id("nextage_torso")

        for g_id in range(self.sim.model.ngeom):
            b_id = int(self.sim.model.geom_bodyid[g_id])
            bname = self.sim.model.body_id2name(b_id) or ""
            if bname.startswith("mount0") or bname.startswith("mount1"):
                self.sim.model.geom_rgba[g_id, 3] = 0.0
                self.sim.model.geom_contype[g_id] = 0
                self.sim.model.geom_conaffinity[g_id] = 0
            elif bname in ("robot0_link0", "robot1_link0"):
                self.sim.model.geom_rgba[g_id, 3] = 0.0

        self._rope_body_ids = np.array(
            [self.sim.model.body_name2id(f"rope_seg_{i:02d}") for i in range(self.rope_n_segments)],
            dtype=np.int32,
        )
        self._grasp_eq_ids = {}
        mj_m = self.sim.model._model
        for rid in range(2):
            for i in range(self.rope_n_segments):
                eq_id = int(mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_EQUALITY, f"grasp_r{rid}_seg{i:02d}"))
                self._grasp_eq_ids[(rid, i)] = eq_id

    def _reset_internal(self) -> None:
        super()._reset_internal()
        self.base_pose = self._init_base_pose.copy()
        self._active_grasp = [None, None]
        for eq_id in self._grasp_eq_ids.values():
            self.sim.data.eq_active[eq_id] = 0
        self._apply_base_pose()

    def _pre_action(self, action: np.ndarray, policy_step: bool = False) -> None:
        if np.any(self._substep_base_delta != 0.0):
            dx, dy, dz, dyaw = (float(v) for v in self._substep_base_delta)
            self.base_pose[0] += dx
            self.base_pose[1] += dy
            self.base_pose[2] += dz
            self.base_pose[3] += dyaw
            self._apply_base_pose()
        super()._pre_action(action, policy_step=policy_step)

    def _apply_base_pose(self) -> None:
        bx, by, bz, byaw = (float(v) for v in self.base_pose)
        q_wxyz = _yaw_deg_to_quat_wxyz(byaw)
        q_xyzw = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float64)
        rot_mat = quat2mat(q_xyzw)

        self.sim.model.body_pos[self.seednoid_base_id] = np.array([bx, by, 0.0], dtype=np.float64)
        self.sim.model.body_quat[self.seednoid_base_id] = q_wxyz
        self.sim.model.body_pos[self.nextage_torso_id] = np.array([bx, by, bz], dtype=np.float64)
        self.sim.model.body_quat[self.nextage_torso_id] = q_wxyz

        for idx, sgn in [(0, -1.0), (1, +1.0)]:
            sh_local = np.array([0.0, sgn * self.shoulder_half_y, 0.0], dtype=np.float64)
            arm_pos = np.array([bx, by, bz], dtype=np.float64) + rot_mat @ sh_local
            self.sim.model.body_pos[self.robot_base_body_ids[idx]] = arm_pos
            self.sim.model.body_quat[self.robot_base_body_ids[idx]] = q_wxyz
            robot = self.robots[idx]
            robot.base_pos = arm_pos.copy()
            robot.base_ori = rot_mat
            if hasattr(robot, "controller") and robot.controller is not None:
                robot.controller.update_base_pose(arm_pos, rot_mat)

        self.sim.forward()
