"""Redmond (NEXTAGE upper + SEED-Noid wheeled base + L/R HX5-D20) T-Shirt Folding Environment.

Builds a physically deformable T-shirt cloth (`<flexcomp type="direct" dim="2">`)
spread flat on a folding table in front of Redmond, with:
  - Exact Redmond embodiment (NEXTAGE torso, SEED-Noid 4-wheel mobile lifter,
    shoulder_half_y=0.29 m, mirrored L/R 20-DOF Robotis HX5-D20 hands)
  - Onboard 3 RGB-D cameras (`head_cam`, `gripper0_gripper_cam`, `gripper1_gripper_cam`)
    plus external `wide_front` & `top_view` recording cameras
  - True T-shirt silhouette (torso + left/right sleeves + collar cutout)
  - Compliant fingertip-to-cloth pinch coupling when HX5-D20 fingers close on fabric
"""

from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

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


def build_tshirt_mesh(
    center_xy: tuple[float, float] = (0.04, 0.00),
    z_height: float = 0.512,
    nx: int = 9,
    ny: int = 13,
    scale: float = 1.10,
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Generate a 2D T-shirt triangle mesh spread flat on the table.

    Coordinate convention (Redmond stands at -X facing +X):
      - X: collar/shoulders (-X, near Redmond) -> bottom hem (+X, bottom of front video)
      - Y: right sleeve (-Y, Redmond's right arm) -> left sleeve (+Y, Redmond's left arm)
    """
    cx, cy = float(center_xy[0]), float(center_xy[1])
    s = float(scale)
    xs = np.linspace(-0.22 * s, 0.22 * s, nx)
    ys = np.linspace(-0.30 * s, 0.30 * s, ny)

    verts: list[tuple[float, float, float]] = []
    idx_map: dict[tuple[int, int], int] = {}
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            in_torso = abs(y) <= 0.155 * s
            in_sleeve = (abs(y) <= 0.305 * s) and (-0.225 * s <= x <= -0.055 * s)
            in_collar = (abs(y) <= 0.060 * s) and (x <= -0.195 * s)
            if (in_torso or in_sleeve) and not in_collar:
                idx_map[(i, j)] = len(verts)
                verts.append((cx + float(x), cy + float(y), float(z_height)))

    elems: list[tuple[int, int, int]] = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            c00 = idx_map.get((i, j))
            c10 = idx_map.get((i + 1, j))
            c01 = idx_map.get((i, j + 1))
            c11 = idx_map.get((i + 1, j + 1))
            if c00 is not None and c10 is not None and c11 is not None and c01 is not None:
                # Mirror diagonal across y=0 so sleeves & collar are 100% left-right symmetric
                if j < ny // 2:
                    elems.append((c00, c10, c11))
                    elems.append((c00, c11, c01))
                else:
                    elems.append((c00, c10, c01))
                    elems.append((c10, c11, c01))
            elif c00 is not None and c10 is not None and c11 is not None:
                elems.append((c00, c10, c11))
            elif c00 is not None and c11 is not None and c01 is not None:
                elems.append((c00, c11, c01))
            elif c00 is not None and c10 is not None and c01 is not None:
                elems.append((c00, c10, c01))
            elif c10 is not None and c11 is not None and c01 is not None:
                elems.append((c10, c11, c01))

    return np.asarray(verts, dtype=np.float64), elems


class RedmondTshirtEnv(TwoArmEnv):
    """Redmond dual-arm wheeled humanoid with a deformable T-shirt spread on a folding table."""

    def __init__(
        self,
        init_base_pos: tuple[float, float, float] = (-0.58, 0.00, 0.32),
        init_yaw_deg: float = 0.0,
        shoulder_half_y: float = 0.29,
        table_center_xy: tuple[float, float] = (0.12, 0.00),
        table_size_xy: tuple[float, float] = (0.76, 1.05),
        table_height: float = 0.50,
        tshirt_scale: float = 1.10,
        tshirt_rgba: tuple[float, float, float, float] = (0.16, 0.50, 0.86, 1.0),
        **kwargs: Any,
    ) -> None:
        self.shoulder_half_y = float(shoulder_half_y)
        self.table_center_xy = np.asarray(table_center_xy, dtype=np.float64)
        self.table_size_xy = np.asarray(table_size_xy, dtype=np.float64)
        self.table_height = float(table_height)
        self.table_top_thick = 0.04
        self.tshirt_scale = float(tshirt_scale)
        self.tshirt_rgba = tuple(float(v) for v in tshirt_rgba)

        self._init_base_pose = np.array(
            [init_base_pos[0], init_base_pos[1], init_base_pos[2], init_yaw_deg],
            dtype=np.float64,
        )
        self.base_pose = self._init_base_pose.copy()
        self._substep_base_delta = np.zeros(4, dtype=np.float64)

        # Build T-shirt mesh geometry once
        self._tshirt_init_verts, self._tshirt_elems = build_tshirt_mesh(
            center_xy=(float(self.table_center_xy[0]) - 0.02, float(self.table_center_xy[1])),
            z_height=self.table_height + 0.010,
            scale=self.tshirt_scale,
        )

        # Compliant pinch coupling state for arm 0 (right) and arm 1 (left)
        # Each entry: dict with 'vids' (list[int]), 'offsets' (np.ndarray Nx3 in EE frame)
        self._pinch_grasp: list[dict[str, Any] | None] = [None, None]
        self._tshirt_body_ids: np.ndarray = np.zeros(0, dtype=np.int32)
        self._tshirt_qpos_adrs: np.ndarray = np.zeros(0, dtype=np.int32)
        self._tshirt_qvel_adrs: np.ndarray = np.zeros(0, dtype=np.int32)

        kwargs.setdefault("robots", ["Panda", "Panda"])
        kwargs.setdefault("gripper_types", ("RobotisHX5Gripper", "RobotisHX5LeftGripper"))
        kwargs.setdefault("env_configuration", "single-arm-opposed")
        super().__init__(**kwargs)

    def reward(self, action: np.ndarray | None = None) -> float:
        return 1.0 if self._check_success() else 0.0

    def get_tshirt_vertices(self) -> np.ndarray:
        """Return current (N, 3) world coordinates of all T-shirt cloth vertices."""
        return np.asarray(self.sim.data.flexvert_xpos, dtype=np.float64).copy()

    def compute_fold_metrics(self) -> dict[str, float]:
        """Compute current bounding-box compactness & fold ratio of the T-shirt."""
        pts = self.get_tshirt_vertices()
        init = self._tshirt_init_verts
        x_span = float(pts[:, 0].max() - pts[:, 0].min())
        y_span = float(pts[:, 1].max() - pts[:, 1].min())
        z_max = float(pts[:, 2].max())
        init_area = float((init[:, 0].max() - init[:, 0].min()) * (init[:, 1].max() - init[:, 1].min()))
        cur_area = x_span * y_span
        area_ratio = cur_area / max(init_area, 1e-6)
        return {
            "x_span_m": x_span,
            "y_span_m": y_span,
            "z_max_m": z_max,
            "area_ratio": area_ratio,
        }

    def _check_success(self) -> bool:
        m = self.compute_fold_metrics()
        s = self.tshirt_scale
        # Neatly folded T-shirt: area reduced to <= 42% of initial spread, flat on table
        return bool(m["area_ratio"] <= 0.42 and m["x_span_m"] <= 0.30 * s and m["y_span_m"] <= 0.36 * s and m["z_max_m"] <= self.table_height + 0.14)

    def engage_cloth_pinch(
        self,
        arm_id: int,
        pinch_point_world: np.ndarray,
        radius_m: float = 0.055,
        max_verts: int = 3,
        hinge_axis: str = "x",
    ) -> int:
        """Bind outermost T-shirt vertices near `pinch_point_world` to the closed HX5-D20 fingertips.

        When `hinge_axis == 'x'` (sleeve fold along Y), only the X offset along the cuff edge is
        preserved so the fabric can hinge and flip 180 deg cleanly without S-curve bunching.
        When `hinge_axis == 'y'` (hem fold along X), only the Y offset along the hem edge is preserved.
        """
        rid = int(arm_id)
        verts = self.get_tshirt_vertices()
        pp = np.asarray(pinch_point_world, dtype=np.float64).reshape(1, 3)
        dists = np.linalg.norm(verts - pp, axis=1)
        vids = np.where(dists <= float(radius_m))[0]
        if len(vids) == 0:
            vids = np.array([int(np.argmin(dists))], dtype=np.int32)
        if len(vids) > int(max_verts):
            order = np.argsort(dists[vids])[: int(max_verts)]
            vids = vids[order]
        obs = self._get_observations()
        ee_p = np.asarray(obs[f"robot{rid}_eef_pos"], dtype=np.float64)
        ee_R = quat2mat(np.asarray(obs[f"robot{rid}_eef_quat"], dtype=np.float64))
        # Anchor center of pinched vertices in EE local frame, plus hinge-only world spread
        center_w = np.mean(verts[vids], axis=0)
        center_local = (center_w - ee_p) @ ee_R
        rel_w = verts[vids] - center_w.reshape(1, 3)
        if hinge_axis == "x":
            rel_w[:, 1] = 0.0
            rel_w[:, 2] = 0.0
        elif hinge_axis == "y":
            rel_w[:, 0] = 0.0
            rel_w[:, 2] = 0.0
        self._pinch_grasp[rid] = {
            "vids": vids.astype(np.int32),
            "center_local": center_local,
            "rel_w": rel_w,
        }
        return int(len(vids))

    def release_cloth_pinch(self, arm_id: int) -> None:
        self._pinch_grasp[int(arm_id)] = None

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

        # 1. SEED-Noid Lower Body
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

        # 2. SEED-Noid Upper Lifter + NEXTAGE Upper Body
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

        # Head + RGB-D camera
        _g(tb, "nx_neck_base", "cylinder", "0.01 0 0.595", "0.046 0.028", c_dark)
        _g(tb, "nx_neck_post", "cylinder", "0.01 0 0.640", "0.036 0.038", c_gray)
        _g(tb, "nx_head_core", "box", "0.015 0 0.705", "0.065 0.062 0.058", c_dark)
        _g(tb, "nx_head_visor", "box", "0.082 0 0.710", "0.008 0.056 0.044", c_gray)
        _g(tb, "nx_eye_l", "cylinder", "0.090 0.036 0.715", "0.018 0.014", c_dark, quat="0.707107 0 0.707107 0")
        _g(tb, "nx_eye_r", "cylinder", "0.090 -0.036 0.715", "0.018 0.014", c_dark, quat="0.707107 0 0.707107 0")
        _g(tb, "nx_rgbd_mount", "box", "0.015 0 0.770", "0.022 0.030 0.025", c_gray)
        _g(tb, "nx_rgbd_bar", "box", "0.030 0 0.795", "0.026 0.105 0.020", c_dark)
        _g(tb, "nx_rgbd_lens", "box", "0.057 0 0.795", "0.003 0.086 0.012", "0.04 0.08 0.14 1")

        # Onboard head RGB-D camera looking down at the folding table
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

    def _load_model(self) -> None:
        super()._load_model()
        bx, by, bz = float(self._init_base_pose[0]), float(self._init_base_pose[1]), float(self._init_base_pose[2])
        self.robots[0].robot_model.set_base_xpos([bx, by - self.shoulder_half_y, bz])
        self.robots[1].robot_model.set_base_xpos([bx, by + self.shoulder_half_y, bz])

        arena = EmptyArena()
        arena.set_origin([0.0, 0.0, 0.0])
        wb = arena.worldbody

        # Lighting
        ET.SubElement(wb, "light", {"pos": "0.2 0.0 2.6", "dir": "0 0 -1", "diffuse": "0.85 0.85 0.85"})

        # Folding table (clean warm-wood top + dark metal legs)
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
                "friction": "1.20 0.005 0.0001",
            },
        )
        ET.SubElement(
            tbl_body,
            "geom",
            {
                "name": "folding_table_top_vis",
                "type": "box",
                "size": f"{hx:.4f} {hy:.4f} {thz:.4f}",
                "pos": f"{tx:.4f} {ty:.4f} {self.table_height - thz - 0.004:.4f}",
                "rgba": "0.90 0.88 0.84 1",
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

        # Deformable T-Shirt (<flexcomp type="direct" dim="2">)
        v_str = " ".join(f"{x:.4f} {y:.4f} {z:.4f}" for x, y, z in self._tshirt_init_verts)
        e_str = " ".join(f"{a} {b} {c}" for a, b, c in self._tshirt_elems)
        rgba_str = " ".join(f"{v:.3f}" for v in self.tshirt_rgba)
        fc = ET.SubElement(
            wb,
            "flexcomp",
            {
                "name": "tshirt",
                "type": "direct",
                "dim": "2",
                "mass": "0.32",
                "radius": "0.006",
                "point": v_str,
                "element": e_str,
                "rgba": rgba_str,
            },
        )
        ET.SubElement(fc, "edge", {"equality": "true", "solref": "0.02 1", "damping": "0.02"})
        ET.SubElement(
            fc,
            "contact",
            {"condim": "3", "contype": "2", "conaffinity": "2", "solref": "0.02 1", "solimp": "0.9 0.95 0.001", "selfcollide": "none"},
        )

        # Add Redmond humanoid visuals
        self._add_redmond_humanoid_visuals(wb)

        # External visualization cameras
        arena.set_camera(
            camera_name="wide_front",
            pos=[1.85, 0.00, 1.52],
            quat=[0.579, 0.406, 0.406, 0.579],
        )
        arena.set_camera(
            camera_name="side_iso",
            pos=[1.15, -0.95, 1.35],
            quat=[0.35, 0.22, 0.52, 0.75],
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

        # Hide Panda's separate pedestals & link0 so arms emerge cleanly from NEXTAGE shoulders
        for g_id in range(self.sim.model.ngeom):
            b_id = int(self.sim.model.geom_bodyid[g_id])
            bname = self.sim.model.body_id2name(b_id) or ""
            if bname.startswith("mount0") or bname.startswith("mount1"):
                self.sim.model.geom_rgba[g_id, 3] = 0.0
                self.sim.model.geom_contype[g_id] = 0
                self.sim.model.geom_conaffinity[g_id] = 0
            elif bname in ("robot0_link0", "robot1_link0"):
                self.sim.model.geom_rgba[g_id, 3] = 0.0

        # Cache T-shirt flex vertex body/qpos/qvel addresses for compliant fingertip pinch
        flex_id = 0
        v_adr = int(self.sim.model.flex_vertadr[flex_id])
        v_num = int(self.sim.model.flex_vertnum[flex_id])
        b_ids = np.asarray(self.sim.model.flex_vertbodyid[v_adr : v_adr + v_num], dtype=np.int32)
        self._tshirt_body_ids = b_ids
        qpos_adrs = []
        qvel_adrs = []
        for bid in b_ids:
            jadr = int(self.sim.model.body_jntadr[bid])
            qpos_adrs.append(int(self.sim.model.jnt_qposadr[jadr]))
            va = int(self.sim.model.jnt_dofadr[jadr])
            qvel_adrs.append(va)
            # Per-vertex aerodynamic & fabric hysteresis damping to suppress out-of-plane fluttering
            self.sim.model.dof_damping[va : va + 3] = 0.035
        self._tshirt_qpos_adrs = np.asarray(qpos_adrs, dtype=np.int32)
        self._tshirt_qvel_adrs = np.asarray(qvel_adrs, dtype=np.int32)

    def _reset_internal(self) -> None:
        super()._reset_internal()
        self.base_pose = self._init_base_pose.copy()
        self._pinch_grasp = [None, None]
        self._apply_base_pose()

    def _pre_action(self, action: np.ndarray, policy_step: bool = False) -> None:
        if np.any(self._substep_base_delta != 0.0):
            dx, dy, dz, dyaw = (float(v) for v in self._substep_base_delta)
            self.base_pose[0] += dx
            self.base_pose[1] += dy
            self.base_pose[2] += dz
            self.base_pose[3] += dyaw
            self._apply_base_pose()

        # Apply compliant pinch tracking for any arm currently pinching T-shirt fabric
        if self._pinch_grasp[0] is not None or self._pinch_grasp[1] is not None:
            for rid in range(2):
                pg = self._pinch_grasp[rid]
                if pg is None:
                    continue
                site_id = self.robots[rid].eef_site_id
                ee_p = np.asarray(self.sim.data.site_xpos[site_id], dtype=np.float64)
                ee_R = np.asarray(self.sim.data.site_xmat[site_id], dtype=np.float64).reshape(3, 3)
                vids = pg["vids"]
                center_w = ee_p + ee_R @ pg["center_local"]
                targets = center_w.reshape(1, 3) + pg["rel_w"]
                for k, vid in enumerate(vids):
                    qa = int(self._tshirt_qpos_adrs[vid])
                    va = int(self._tshirt_qvel_adrs[vid])
                    cur_q = self.sim.data.qpos[qa : qa + 3]
                    # Clamp above table surface so fabric never penetrates the table
                    tgt = targets[k].copy()
                    tgt[2] = max(self.table_height + 0.008, float(tgt[2]))
                    # In MuJoCo flexcomp, slide-joint qpos is relative to initial vertex position
                    tgt_q = tgt - self._tshirt_init_verts[vid]
                    self.sim.data.qpos[qa : qa + 3] = 0.65 * cur_q + 0.35 * tgt_q
                    self.sim.data.qvel[va : va + 3] *= 0.25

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
