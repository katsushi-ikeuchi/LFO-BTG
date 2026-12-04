"""MuJoCo / robosuite Wheeled Dual-Arm Humanoid Environment:
  - Upper body : Kawada NEXTAGE style (white/dark-gray torso, bright orange shoulder guards,
                 pan-tilt neck with stereo cameras + top RGB-D bar, dual 7-DOF arms)
  - Hands      : 20-DOF Robotis HX5-D20 Right Hand (right arm) + Mirrored Left Hand (left arm)
  - Lower body : SEED-Noid style (white + metallic cyan-blue telescoping lifter column,
                 waist turntable with blue ring gear, 4-wheel mobile base)

Scene layout matches TwoDeskDualMobilePegEnv (Right Desk y=-0.50 m with blue square peg,
Left Desk y=+0.50 m with 1.0 mm clearance square hole) so the same LfO skills and GaP v3
workflow structure transfer directly across embodiments.
"""

from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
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


def _lookat_quat_wxyz(cam_pos: list[float], target_pos: list[float]) -> list[float]:
    """Compute MuJoCo camera quaternion [w, x, y, z] looking from cam_pos toward target_pos (world +Z up)."""
    from scipy.spatial.transform import Rotation as _R
    fwd = np.asarray(target_pos, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    z_cam = -fwd  # MuJoCo camera looks along -Z
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_cam = np.cross(up, z_cam)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    rot = np.column_stack([x_cam, y_cam, z_cam])
    q = _R.from_matrix(rot).as_quat()  # xyzw
    return [float(q[3]), float(q[0]), float(q[1]), float(q[2])]


class NextageSeednoidPegEnv(TwoArmEnv):
    """Single wheeled dual-arm humanoid (NEXTAGE upper + SEED-Noid lower + L/R HX5-D20)."""

    def __init__(
        self,
        desk_distance_m: float = 1.00,
        init_base_pos: tuple[float, float, float] = (-0.82, 0.00, 0.36),
        init_yaw_deg: float = 0.0,
        shoulder_half_y: float = 0.29,
        peg_width_m: float = 0.045,
        peg_length_m: float = 0.360,
        peg_density: float = 90.0,
        hole_clearance_m: float = 0.001,
        box_outer_m: float | None = None,
        box_offset_xy: tuple[float, float] = (0.0, 0.0),
        box_yaw_deg: float = 0.0,
        gripper_types: tuple[str, str] = ("RobotisHX5Gripper", "RobotisHX5LeftGripper"),
        **kwargs,
    ):
        self.desk_size_xy = 0.50
        self.desk_height = 0.50
        self.desk_top_thick = 0.04
        self.desk_distance_m = float(desk_distance_m)
        self.shoulder_half_y = float(shoulder_half_y)

        # Robots face +X -> RIGHT desk is -Y, LEFT desk is +Y
        self.right_desk_xy = np.array([0.00, -self.desk_distance_m / 2.0], dtype=np.float64)
        self.left_desk_xy = np.array([0.00, +self.desk_distance_m / 2.0], dtype=np.float64)
        self.box_center_xy = self.left_desk_xy + np.array(box_offset_xy, dtype=np.float64)
        self.box_yaw_deg = float(box_yaw_deg)

        # Square peg (45 x 45 x 360 mm, lightweight 90 kg/m^3)
        self.peg_width_m = float(peg_width_m)
        self.peg_length_m = float(peg_length_m)
        self.peg_density = float(peg_density)
        self.peg_half_size = np.array(
            [self.peg_width_m / 2.0, self.peg_width_m / 2.0, self.peg_length_m / 2.0],
            dtype=np.float64,
        )

        # Holed box on Left Desk
        self.hole_clearance_m = float(hole_clearance_m)
        self.hole_width_m = self.peg_width_m + self.hole_clearance_m
        self.box_outer_m = float(box_outer_m) if box_outer_m is not None else max(0.140, self.hole_width_m + 0.110)
        self.box_height_m = 0.070
        self.floor_thick_m = 0.010
        self.hole_depth_m = self.box_height_m - self.floor_thick_m

        # Single humanoid base pose: [x, y, lifter_z, yaw_deg]
        self._init_base_pose = np.array(
            [init_base_pos[0], init_base_pos[1], init_base_pos[2], init_yaw_deg],
            dtype=np.float64,
        )
        self.base_pose = self._init_base_pose.copy()
        self._substep_base_delta = np.zeros(4, dtype=np.float64)

        kwargs.setdefault("env_configuration", "single-arm-parallel")
        super().__init__(robots=["Panda", "Panda"], gripper_types=list(gripper_types), **kwargs)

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
        cx, cy = float(center_xy[0]), float(center_xy[1])
        half_xy = self.desk_size_xy / 2.0
        top_hz = self.desk_top_thick / 2.0
        leg_h = self.desk_height - self.desk_top_thick
        leg_hz = leg_h / 2.0
        leg_r = 0.020
        leg_off = half_xy - 0.035

        top_rgba = [0.92, 0.90, 0.86, 1.0]
        leg_rgba = [0.35, 0.36, 0.38, 1.0]
        return [
            (f"{prefix}_top", [half_xy, half_xy, top_hz], [cx, cy, self.desk_height - top_hz], top_rgba),
            (f"{prefix}_leg_pp", [leg_r, leg_r, leg_hz], [cx + leg_off, cy + leg_off, leg_hz], leg_rgba),
            (f"{prefix}_leg_pm", [leg_r, leg_r, leg_hz], [cx + leg_off, cy - leg_off, leg_hz], leg_rgba),
            (f"{prefix}_leg_mp", [leg_r, leg_r, leg_hz], [cx - leg_off, cy + leg_off, leg_hz], leg_rgba),
            (f"{prefix}_leg_mm", [leg_r, leg_r, leg_hz], [cx - leg_off, cy - leg_off, leg_hz], leg_rgba),
        ]

    def _inject_humanoid_visuals(self, worldbody: ET.Element) -> None:
        """Add visual-only NEXTAGE upper body + SEED-Noid wheeled lower body to worldbody."""
        # Colors matching user's NEXTAGE and SEED-Noid reference photos
        c_white = "0.93 0.94 0.96 1"
        c_dark = "0.18 0.19 0.22 1"
        c_gray = "0.42 0.44 0.48 1"
        c_silver = "0.75 0.78 0.82 1"
        c_orange = "0.96 0.44 0.05 1"   # NEXTAGE iconic shoulder guards
        c_cyan = "0.06 0.56 0.78 1"     # SEED-Noid metallic cyan-blue lifter brackets & waist ring
        c_wheel = "0.12 0.12 0.14 1"
        c_lens = "0.08 0.16 0.30 1"

        def _g(parent: ET.Element, name: str, gtype: str, pos: str, size: str, rgba: str, quat: str = "1 0 0 0") -> None:
            ET.SubElement(
                parent,
                "geom",
                {
                    "name": name,
                    "type": gtype,
                    "pos": pos,
                    "quat": quat,
                    "size": size,
                    "rgba": rgba,
                    "contype": "0",
                    "conaffinity": "0",
                    "group": "1",
                },
            )

        # ---------------------------------------------------------------------
        # 1. SEED-Noid Lower Body (wheeled base + lower lifter leg, fixed on floor z=0)
        # ---------------------------------------------------------------------
        lb = ET.SubElement(worldbody, "body", {"name": "seednoid_base", "pos": "-0.82 0 0"})
        # Main wheeled chassis
        _g(lb, "sn_chassis_main", "box", "0 0 0.095", "0.24 0.22 0.050", c_dark)
        _g(lb, "sn_chassis_top", "box", "0 0 0.150", "0.22 0.20 0.012", c_gray)
        _g(lb, "sn_chassis_trim_l", "box", "0 0.222 0.100", "0.21 0.006 0.014", c_cyan)
        _g(lb, "sn_chassis_trim_r", "box", "0 -0.222 0.100", "0.21 0.006 0.014", c_cyan)
        _g(lb, "sn_chassis_bumper_f", "box", "0.242 0 0.075", "0.010 0.19 0.022", c_gray)
        # 4 omni/mecanum wheels (axis along Y -> quat Rx(90 deg) = 0.7071 0.7071 0 0)
        q_wy = "0.707107 0.707107 0 0"
        for tag, wx, wy in [("fl", 0.16, 0.235), ("fr", 0.16, -0.235), ("rl", -0.16, 0.235), ("rr", -0.16, -0.235)]:
            _g(lb, f"sn_wheel_{tag}", "cylinder", f"{wx} {wy} 0.065", "0.065 0.026", c_wheel, quat=q_wy)
            _g(lb, f"sn_hub_{tag}", "cylinder", f"{wx} {wy * 1.04:.4f} 0.065", "0.032 0.028", c_silver, quat=q_wy)

        # Lower SEED-Noid lifter segment (white side shells + cyan-blue central bracket)
        _g(lb, "sn_ankle_bracket", "box", "-0.02 0 0.195", "0.075 0.085 0.045", c_cyan)
        _g(lb, "sn_lower_core", "box", "-0.02 0 0.34", "0.058 0.065 0.15", c_dark)
        _g(lb, "sn_lower_shell_l", "box", "-0.02 0.078 0.34", "0.065 0.016 0.145", c_white)
        _g(lb, "sn_lower_shell_r", "box", "-0.02 -0.078 0.34", "0.065 0.016 0.145", c_white)
        _g(lb, "sn_knee_joint", "cylinder", "-0.02 0 0.49", "0.048 0.095", c_cyan, quat=q_wy)

        # ---------------------------------------------------------------------
        # 2. SEED-Noid Upper Lifter + Waist Turntable + Kawada NEXTAGE Upper Body
        #    (moves vertically with lifter height `z`!)
        # ---------------------------------------------------------------------
        tb = ET.SubElement(worldbody, "body", {"name": "nextage_torso", "pos": "-0.82 0 0.36"})
        # Upper SEED-Noid lifter column extended downward (-0.28..+0.26) so NO gap ever appears even at max lift!
        _g(tb, "sn_upper_core", "box", "-0.02 0 -0.02", "0.048 0.056 0.28", c_dark)
        _g(tb, "sn_upper_shell_l", "box", "-0.02 0.066 -0.02", "0.056 0.014 0.27", c_white)
        _g(tb, "sn_upper_shell_r", "box", "-0.02 -0.066 -0.02", "0.056 0.014 0.27", c_white)
        _g(tb, "sn_upper_trim_l", "box", "-0.02 0.074 -0.18", "0.058 0.008 0.028", c_cyan)
        _g(tb, "sn_upper_trim_r", "box", "-0.02 -0.074 -0.18", "0.058 0.008 0.028", c_cyan)
        # SEED-Noid waist turntable (silver disc + metallic cyan-blue gear ring + dark waist cylinder)
        _g(tb, "sn_waist_gear", "cylinder", "-0.01 0 0.265", "0.138 0.012", c_cyan)
        _g(tb, "sn_waist_plate", "cylinder", "-0.01 0 0.282", "0.130 0.010", c_silver)
        _g(tb, "nx_waist_cyl", "cylinder", "0 0 0.345", "0.076 0.062", c_dark)

        # NEXTAGE Chest & Backpack Torso scaled cleanly to shoulder_half_y = 0.29 m (58 cm span)
        _g(tb, "nx_pelvis_block", "box", "0.01 0 0.315", "0.11 0.175 0.042", c_white)
        _g(tb, "nx_chest_main", "box", "0.02 0 0.445", "0.115 0.170 0.125", c_white)
        _g(tb, "nx_chest_front_trim", "box", "0.137 0 0.465", "0.008 0.110 0.080", c_white)
        _g(tb, "nx_chest_badge", "box", "0.144 0 0.505", "0.004 0.048 0.014", c_orange)
        _g(tb, "nx_chest_side_l", "box", "0.00 0.178 0.435", "0.095 0.028 0.095", c_gray)
        _g(tb, "nx_chest_side_r", "box", "0.00 -0.178 0.435", "0.095 0.028 0.095", c_gray)
        _g(tb, "nx_backpack", "box", "-0.135 0 0.460", "0.075 0.175 0.135", c_white)
        _g(tb, "nx_backpack_accent", "box", "-0.212 0 0.460", "0.006 0.135 0.095", c_gray)

        # NEXTAGE Iconic Orange Shoulder Guards & Horizontal Shoulder Brackets (hiding link0 cleanly!)
        sy = self.shoulder_half_y
        for side, sgn in [("l", +1.0), ("r", -1.0)]:
            # Horizontal dark-gray shoulder beam connecting torso directly to arm joint1
            _g(tb, f"nx_sh_beam_{side}", "box", f"0.00 {sgn * (sy * 0.68):.3f} 0.365", f"0.072 {sy * 0.42:.3f} 0.068", c_gray)
            _g(tb, f"nx_sh_block_{side}", "box", f"0.01 {sgn * (sy - 0.01):.3f} 0.455", "0.085 0.068 0.090", c_gray)
            _g(tb, f"nx_sh_orange_top_{side}", "box", f"0.01 {sgn * (sy + 0.015):.3f} 0.558", "0.084 0.076 0.022", c_orange)
            _g(tb, f"nx_sh_orange_out_{side}", "box", f"0.01 {sgn * (sy + 0.085):.3f} 0.512", "0.076 0.018 0.055", c_orange)
            _g(tb, f"nx_sh_pad_{side}", "box", f"-0.01 {sgn * (sy * 0.72):.3f} 0.588", "0.095 0.068 0.012", c_gray)
            _g(tb, f"nx_arm_collar_{side}", "cylinder", f"0.0 {sgn * sy:.3f} 0.320", "0.064 0.060", c_dark)

        # NEXTAGE Neck + Stereo Eyes + Top RGB-D Bar Camera (pitched down 32 deg to see both desks + chest handover!)
        _g(tb, "nx_neck_base", "cylinder", "0.01 0 0.615", "0.042 0.045", c_dark)
        _g(tb, "nx_neck_bracket", "box", "0.01 0 0.685", "0.040 0.050 0.055", c_dark)
        q_wx = "0.707107 0 0.707107 0"
        _g(tb, "nx_eye_l", "cylinder", "0.055 0.058 0.725", "0.022 0.032", c_dark, quat=q_wx)
        _g(tb, "nx_eye_r", "cylinder", "0.055 -0.058 0.725", "0.022 0.032", c_dark, quat=q_wx)
        _g(tb, "nx_lens_l", "cylinder", "0.088 0.058 0.725", "0.016 0.004", c_lens, quat=q_wx)
        _g(tb, "nx_lens_r", "cylinder", "0.088 -0.058 0.725", "0.016 0.004", c_lens, quat=q_wx)
        _g(tb, "nx_rgbd_mount", "box", "0.015 0 0.770", "0.022 0.030 0.025", c_gray)
        _g(tb, "nx_rgbd_bar", "box", "0.035 0 0.800", "0.024 0.105 0.020", c_dark)
        _g(tb, "nx_rgbd_visor", "box", "0.060 0 0.800", "0.003 0.085 0.012", c_lens)
        q_head = _lookat_quat_wxyz([0.07, 0.0, 0.80], [0.95, 0.0, 0.22])
        ET.SubElement(
            tb,
            "camera",
            {
                "name": "head_cam",
                "pos": "0.07 0 0.80",
                "quat": f"{q_head[0]:.6f} {q_head[1]:.6f} {q_head[2]:.6f} {q_head[3]:.6f}",
                "fovy": "78",
            },
        )

    def _load_model(self):
        super()._load_model()
        # Mount both Panda arms at the humanoid's right (-Y) and left (+Y) shoulders
        bx, by, bz = float(self._init_base_pose[0]), float(self._init_base_pose[1]), float(self._init_base_pose[2])
        self.robots[0].robot_model.set_base_xpos([bx, by - self.shoulder_half_y, bz])
        self.robots[1].robot_model.set_base_xpos([bx, by + self.shoulder_half_y, bz])

        mujoco_arena = EmptyArena()
        mujoco_arena.set_origin([0, 0, 0])

        # Overview cameras framing the full NEXTAGE×SEED-Noid humanoid (wheels to head RGB-D) + both desks
        mujoco_arena.set_camera(
            camera_name="wide_front",
            pos=[2.15, 0.0, 1.38],
            quat=_lookat_quat_wxyz([2.15, 0.0, 1.38], [-0.40, 0.0, 0.72]),
        )
        mujoco_arena.set_camera(
            camera_name="wide_top",
            pos=[-0.25, 0.0, 2.55],
            quat=[0.7071, 0.0, 0.0, -0.7071],
        )
        mujoco_arena.set_camera(
            camera_name="wide_quarter",
            pos=[1.45, -1.55, 1.35],
            quat=_lookat_quat_wxyz([1.45, -1.55, 1.35], [-0.45, 0.0, 0.75]),
        )

        # Orthogonal close-up cameras at Left Desk for zero-oracle visual servoing
        ly = float(self.left_desk_xy[1])
        mujoco_arena.set_camera(
            camera_name="left_front",
            pos=[0.55, ly, 0.68],
            quat=[0.5000, 0.5000, 0.5000, 0.5000],
        )
        mujoco_arena.set_camera(
            camera_name="left_side",
            pos=[0.0, ly + 0.55, 0.68],
            quat=[0.0, 0.0, 0.7071, 0.7071],
        )

        # Static desks + holed box
        self._static_specs: list[tuple[str, list[float], list[float], list[float], list[float], np.ndarray]] = []
        q_ident = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        desk_friction = [0.5, 5e-3, 1e-4]
        for name, sz, pos, rgba in self._build_desk_specs("right_desk", self.right_desk_xy):
            self._static_specs.append((name, sz, pos, rgba, desk_friction, q_ident))
        for name, sz, pos, rgba in self._build_desk_specs("left_desk", self.left_desk_xy):
            self._static_specs.append((name, sz, pos, rgba, desk_friction, q_ident))

        R_box = self.box_outer_m / 2.0
        h = self.hole_width_m / 2.0
        w_half = (R_box - h) / 2.0
        c_off = h + w_half
        wall_hz = self.hole_depth_m / 2.0
        floor_hz = self.floor_thick_m / 2.0
        box_x, box_y = float(self.box_center_xy[0]), float(self.box_center_xy[1])
        lz = self.desk_height
        box_rgba = [0.76, 0.78, 0.82, 1.0]
        floor_rgba = [0.16, 0.17, 0.20, 1.0]
        wall_friction = [0.12, 0.005, 0.0001]
        yaw_rad = math.radians(self.box_yaw_deg)
        cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
        q_box = _yaw_deg_to_quat_wxyz(self.box_yaw_deg)

        def _rot_xy(ox: float, oy: float, z: float) -> list[float]:
            return [box_x + cy * ox - sy * oy, box_y + sy * ox + cy * oy, z]

        box_parts_raw = [
            ("box_floor", [R_box, R_box, floor_hz], _rot_xy(0.0, 0.0, lz + floor_hz), floor_rgba),
            ("box_wall_nx", [w_half, R_box, wall_hz], _rot_xy(-c_off, 0.0, lz + self.floor_thick_m + wall_hz), box_rgba),
            ("box_wall_px", [w_half, R_box, wall_hz], _rot_xy(+c_off, 0.0, lz + self.floor_thick_m + wall_hz), box_rgba),
            ("box_wall_ny", [h, w_half, wall_hz], _rot_xy(0.0, -c_off, lz + self.floor_thick_m + wall_hz), box_rgba),
            ("box_wall_py", [h, w_half, wall_hz], _rot_xy(0.0, +c_off, lz + self.floor_thick_m + wall_hz), box_rgba),
        ]
        for name, sz, pos, rgba in box_parts_raw:
            self._static_specs.append((name, sz, pos, rgba, wall_friction, q_box))

        self.static_objects = [
            BoxObject(name=name, size=sz, rgba=rgba, friction=fric, joints=None)
            for name, sz, _pos, rgba, fric, _q in self._static_specs
        ]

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
        # Inject NEXTAGE upper body + SEED-Noid wheeled lower body visuals
        self._inject_humanoid_visuals(self.model.worldbody)

        # Hide Panda's separate black mobile pedestals (mount0/mount1) AND the bell-shaped fixed base (link0)
        # so the arms emerge cleanly from the NEXTAGE horizontal shoulder frames!
        for body in self.model.worldbody.findall(".//body"):
            bname = body.attrib.get("name", "")
            if bname.startswith("mount0") or bname.startswith("mount1"):
                for g in body.findall(".//geom"):
                    g.attrib["rgba"] = "0 0 0 0"
                    g.attrib["contype"] = "0"
                    g.attrib["conaffinity"] = "0"
            elif bname in ("robot0_link0", "robot1_link0"):
                for g in body.findall("geom"):
                    g.attrib["rgba"] = "0 0 0 0"
                    g.attrib["contype"] = "0"
                    g.attrib["conaffinity"] = "0"

    def _setup_references(self):
        super()._setup_references()
        self.robot_base_body_ids = [
            self.sim.model.body_name2id("robot0_base"),
            self.sim.model.body_name2id("robot1_base"),
        ]
        self.seednoid_base_id = self.sim.model.body_name2id("seednoid_base")
        self.nextage_torso_id = self.sim.model.body_name2id("nextage_torso")
        self.peg_body_id = self.sim.model.body_name2id(self.peg.root_body)
        self.peg_joint_name = self.peg.joints[0]
        self.static_body_ids = [
            self.sim.model.body_name2id(obj.root_body) for obj in self.static_objects
        ]

    def _reset_internal(self):
        super()._reset_internal()
        for bid, (_name, _sz, pos, _rgba, _fric, quat) in zip(self.static_body_ids, self._static_specs):
            self.sim.model.body_pos[bid] = np.array(pos, dtype=np.float64)
            self.sim.model.body_quat[bid] = quat

        rx, ry = float(self.right_desk_xy[0]), float(self.right_desk_xy[1])
        peg_pos = np.array([rx, ry, self.desk_height + self.peg_width_m / 2.0 + 0.0005], dtype=np.float64)
        peg_quat_wxyz = np.array([math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0], dtype=np.float64)
        self.sim.data.set_joint_qpos(self.peg_joint_name, np.concatenate([peg_pos, peg_quat_wxyz]))

        self.base_pose = self._init_base_pose.copy()
        self._substep_base_delta[:] = 0.0
        self._apply_base_pose()

    def _is_peg_clamped(self, robot_id: int = 0) -> bool:
        prefix = f"gripper{robot_id}_"
        thumb_hit = False
        finger_hit = False
        thumb_bodies = {
            f"{prefix}finger_r_link1", f"{prefix}finger_r_link2", f"{prefix}finger_r_link3",
            f"{prefix}finger_r_link4", f"{prefix}finger_end_r_link1",
            f"{prefix}finger_l_link1", f"{prefix}finger_l_link2", f"{prefix}finger_l_link3",
            f"{prefix}finger_l_link4", f"{prefix}finger_end_l_link1",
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
                if other in thumb_bodies:
                    thumb_hit = True
                elif (
                    f"{prefix}finger_r_link" in other
                    or f"{prefix}finger_end_r_link" in other
                    or f"{prefix}finger_l_link" in other
                    or f"{prefix}finger_end_l_link" in other
                ):
                    finger_hit = True
        return thumb_hit and finger_hit

    def _pre_action(self, action, policy_step=False):
        if np.any(self._substep_base_delta != 0.0):
            dx, dy, dz, dyaw = (float(v) for v in self._substep_base_delta)
            clamped = self._is_peg_clamped(0) or self._is_peg_clamped(1)
            self.base_pose[0] += dx
            self.base_pose[1] += dy
            self.base_pose[2] += dz
            self.base_pose[3] += dyaw
            self._apply_base_pose()
            for idx in range(2):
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

    def _apply_base_pose(self) -> None:
        bx, by, bz, byaw = (float(v) for v in self.base_pose)
        q_wxyz = _yaw_deg_to_quat_wxyz(byaw)
        q_xyzw = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float64)
        rot_mat = quat2mat(q_xyzw)

        # SEED-Noid wheeled base sits on floor z=0; NEXTAGE torso & both arms move with (bx, by, bz)
        self.sim.model.body_pos[self.seednoid_base_id] = np.array([bx, by, 0.0], dtype=np.float64)
        self.sim.model.body_quat[self.seednoid_base_id] = q_wxyz
        self.sim.model.body_pos[self.nextage_torso_id] = np.array([bx, by, bz], dtype=np.float64)
        self.sim.model.body_quat[self.nextage_torso_id] = q_wxyz

        # Upright shoulder mounts preserving 100% of verified Panda OSC kinematics & workspace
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

    def get_peg_pos(self) -> np.ndarray:
        return np.asarray(self.sim.data.body_xpos[self.peg_body_id], dtype=np.float64).copy()

    def get_base_pose_dict(self, robot_id: int = 0) -> dict[str, Any]:
        bx, by, bz, byaw = (float(v) for v in self.base_pose)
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
    out_dir = repo / "outputs/nextage_seednoid_preview"
    out_dir.mkdir(parents=True, exist_ok=True)

    c0 = load_controller_config(default_controller="OSC_POSE")
    c1 = load_controller_config(default_controller="OSC_POSE")
    for c in (c0, c1):
        c["kp"] = 260.0
        c["damping_ratio"] = 1.2

    env = NextageSeednoidPegEnv(
        controller_configs=[c0, c1],
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["wide_front", "head_cam", "wide_quarter"],
        camera_heights=480,
        camera_widths=640,
        camera_depths=False,
        control_freq=20,
        horizon=200,
    )
    try:
        obs = env.reset()
        # Elbow-out mirrored dual-arm ready posture (wider central chest workspace!)
        rest_q0 = np.array([-0.24, 0.08, 0.28, -1.42, -0.18, 1.18, -2.35], dtype=np.float64)
        q7_mirror = -1.5 * math.pi - rest_q0[6]
        rest_q1 = np.array([-rest_q0[0], rest_q0[1], -rest_q0[2], rest_q0[3], -rest_q0[4], rest_q0[5], q7_mirror], dtype=np.float64)
        for idx, rq in enumerate([rest_q0, rest_q1]):
            env.robots[idx].init_qpos = rq.copy()
            if hasattr(env.robots[idx].controller, "initial_joint"):
                env.robots[idx].controller.initial_joint = rq.copy()
            for j, val in enumerate(rq):
                jid = env.sim.model.joint_name2id(f"robot{idx}_joint{j + 1}")
                env.sim.data.qpos[env.sim.model.jnt_qposadr[jid]] = float(val)
        env.sim.forward()
        preshape = robotis_hx5_gripper.compute_size_cal2_preshape((0.0225, 0.0225, 0.120))
        act = np.concatenate([np.zeros(6), preshape, np.zeros(6), preshape])
        for _ in range(15):
            obs, _, _, _ = env.step(act)

        imageio.imwrite(out_dir / "wide_front.png", obs["wide_front_image"][::-1])
        imageio.imwrite(out_dir / "head_cam.png", obs["head_cam_image"][::-1])
        imageio.imwrite(out_dir / "wide_quarter.png", obs["wide_quarter_image"][::-1])
        print("Saved NEXTAGE x SEED-Noid preview to", out_dir)
    finally:
        env.close()


if __name__ == "__main__":
    main()
