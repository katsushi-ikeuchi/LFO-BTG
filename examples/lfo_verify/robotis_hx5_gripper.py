"""Robotis HX5-D20 Right Hand (20-DOF 5-finger) GripperModel for robosuite / MuJoCo.

Generated directly from the exact kinematics, inertials, joint limits, STL meshes,
wrist camera (`camera_joint` -> `gripper_cam`), and Franka attachment
(panda_hand -> hx5_d20_right_base: xyz="0 0 0", rpy="0 -pi/2 0")
in ``assets/panda_hx5/panda_hx5_right_custom.urdf``
(identical to ``size_cal2.py`` / ``grasp_active_size.py`` with custom wrist camera pose).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from robosuite.models.grippers import ALL_GRIPPERS, GRIPPER_MAPPING
from robosuite.models.grippers.gripper_model import GripperModel

REPO_ROOT = Path(__file__).resolve().parents[2]
URDF_SOURCE = REPO_ROOT / "assets" / "panda_hx5" / "panda_hx5_right_custom.urdf"
MESH_ROOT = REPO_ROOT / "assets" / "panda_hx5"
MJCF_OUT = Path(__file__).resolve().parent / "assets" / "robotis_hx5_right_gripper.xml"


def _rpy_to_quat_wxyz(rpy: tuple[float, float, float]) -> str:
    r, p, y = rpy
    cr, sr = math.cos(r * 0.5), math.sin(r * 0.5)
    cp, sp = math.cos(p * 0.5), math.sin(p * 0.5)
    cy, sy = math.cos(y * 0.5), math.sin(y * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    yv = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return f"{w:.6f} {x:.6f} {yv:.6f} {z:.6f}"


def compute_size_cal2_preshape(half_extents: tuple[float, float, float] = (0.015, 0.015, 0.060)) -> np.ndarray:
    """Exact ``size_cal2.py`` / ``grasp_active_size.py`` 20-DOF finger preshape."""
    dx, dy = float(half_extents[0]), float(half_extents[1])
    q = np.zeros(20, dtype=np.float64)
    base_clearance = 0.30
    x_offset = max(0.0, (dx - 0.015) * 1.5)
    y_offset = (dy - 0.04) * 1.5
    q[2::4] += base_clearance + x_offset
    q[3::4] += base_clearance + x_offset
    q[1::4] += y_offset * 0.5
    # Thumb preshape (opposing fingers)
    q[0] = 0.175   # +10 deg roll
    q[1] = -1.745  # -100 deg flexion
    q[2] = 0.175   # +10 deg
    q[3] = 0.0
    # Respect joint limits from URDF (j6/10/14/18 >= 0.0)
    for i in range(1, 5):
        q[i * 4 + 1] = max(0.0, q[i * 4 + 1])
    return q


def build_hx5_mjcf(out_path: Path = MJCF_OUT) -> Path:
    """Parse ``panda_hx5_right.urdf`` and emit robosuite-compatible MuJoCo gripper XML."""
    tree = ET.parse(URDF_SOURCE)
    root = tree.getroot()

    links: dict[str, ET.Element] = {el.attrib["name"]: el for el in root.findall("link")}
    children_of: dict[str, list[ET.Element]] = {}
    for j in root.findall("joint"):
        parent = j.find("parent").attrib["link"]
        children_of.setdefault(parent, []).append(j)

    # Collect unique meshes under hx5_d20_right_base
    mesh_map: dict[str, str] = {}
    ordered_joints: list[tuple[str, float, float]] = []

    def _collect_meshes(link_name: str) -> None:
        lk = links[link_name]
        for vis in lk.findall("visual"):
            m = vis.find("geometry/mesh")
            if m is not None:
                rel = m.attrib["filename"]
                abs_p = str((MESH_ROOT / rel).resolve())
                mname = Path(rel).stem
                mesh_map[mname] = abs_p
        for j in children_of.get(link_name, []):
            _collect_meshes(j.find("child").attrib["link"])

    _collect_meshes("hx5_d20_right_base")

    mj = ET.Element("mujoco", {"model": "robotis_hx5_right"})
    asset = ET.SubElement(mj, "asset")
    for mname, abs_p in sorted(mesh_map.items()):
        ET.SubElement(asset, "mesh", {"name": mname, "file": abs_p, "scale": "0.001 0.001 0.001"})

    actuator = ET.SubElement(mj, "actuator")
    worldbody = ET.SubElement(mj, "worldbody")

    # Root body attached to robosuite panda right_hand (which already has Rz(-45 deg) == panda_hand)
    rg = ET.SubElement(worldbody, "body", {"name": "right_gripper", "pos": "0 0 0", "quat": "1 0 0 0"})
    ET.SubElement(rg, "site", {"name": "ft_frame", "pos": "0 0 0", "size": "0.01", "rgba": "1 0 0 1", "type": "sphere", "group": "1"})
    ET.SubElement(rg, "inertial", {"pos": "0 0 0.04", "mass": "0.15", "diaginertia": "0.002 0.002 0.002"})

    # EEF / grip_site: centered in the grasp pocket between thumb & middle finger (~14 cm along palm)
    # Note: hx5_d20_right_base is rotated Ry(-90 deg) from panda_hand, so palm +Z points along panda_hand -X,
    # and panda_hand +Z points out of the palm face (toward the fingers in preshape).
    # Keep eef at the exact panda_hx5_right.urdf tcp frame (xyz="0 0 0.10" in panda_hand) for clean OSC control!
    # Exact panda_hx5_right.urdf tcp_joint position (xyz="0 0 0.1" on panda_hand) for stable OSC_POSE
    eef = ET.SubElement(rg, "body", {"name": "eef", "pos": "0 0 0.100", "quat": "1 0 0 0"})
    ET.SubElement(eef, "site", {"name": "grip_site", "pos": "0 0 0", "size": "0.008", "rgba": "1 0 0 0.5", "type": "sphere", "group": "1"})
    ET.SubElement(eef, "site", {"name": "ee_x", "pos": "0.08 0 0", "size": "0.004 0.08", "quat": "0.707105 0 0.707108 0", "rgba": "1 0 0 0", "type": "cylinder", "group": "1"})
    ET.SubElement(eef, "site", {"name": "ee_y", "pos": "0 0.08 0", "size": "0.004 0.08", "quat": "0.707105 0.707108 0 0", "rgba": "0 1 0 0", "type": "cylinder", "group": "1"})
    ET.SubElement(eef, "site", {"name": "ee_z", "pos": "0 0 0.08", "size": "0.004 0.08", "quat": "1 0 0 0", "rgba": "0 0 1 0", "type": "cylinder", "group": "1"})
    ET.SubElement(eef, "site", {"name": "grip_site_cylinder", "pos": "0 0 0", "size": "0.004 10", "rgba": "0 1 0 0.25", "type": "cylinder", "group": "1"})

    def _add_link_body(parent_el: ET.Element, link_name: str, pos_str: str, quat_str: str, joint_el: ET.Element | None) -> None:
        lk = links[link_name]
        b = ET.SubElement(parent_el, "body", {"name": link_name, "pos": pos_str, "quat": quat_str})

        # Inertial
        iner = lk.find("inertial")
        if iner is not None:
            orig = iner.find("origin")
            ipos = orig.attrib.get("xyz", "0 0 0") if orig is not None else "0 0 0"
            mass = max(0.005, float(iner.find("mass").attrib["value"]))
            ine = iner.find("inertia")
            ixx = max(1e-5, float(ine.attrib["ixx"]))
            iyy = max(1e-5, float(ine.attrib["iyy"]))
            izz = max(1e-5, float(ine.attrib["izz"]))
            ET.SubElement(b, "inertial", {"pos": ipos, "mass": f"{mass:.6f}", "diaginertia": f"{ixx:.6e} {iyy:.6e} {izz:.6e}"})
        else:
            ET.SubElement(b, "inertial", {"pos": "0 0 0", "mass": "0.01", "diaginertia": "1e-5 1e-5 1e-5"})

        # Joint (if revolute)
        if joint_el is not None and joint_el.attrib.get("type") == "revolute":
            jname = joint_el.attrib["name"]
            axis = joint_el.find("axis").attrib["xyz"]
            lim = joint_el.find("limit")
            lo, hi = float(lim.attrib["lower"]), float(lim.attrib["upper"])
            ET.SubElement(
                b,
                "joint",
                {
                    "name": jname,
                    "type": "hinge",
                    "axis": axis,
                    "limited": "true",
                    "range": f"{lo:.4f} {hi:.4f}",
                    "damping": "0.35",
                    "armature": "0.01",
                },
            )
            ordered_joints.append((jname, lo, hi))

        # Visual & Collision geoms
        vis = lk.find("visual")
        if vis is not None:
            m = vis.find("geometry/mesh")
            bx = vis.find("geometry/box")
            if m is not None:
                mname = Path(m.attrib["filename"]).stem
                ET.SubElement(
                    b,
                    "geom",
                    {
                        "name": f"{link_name}_vis",
                        "type": "mesh",
                        "mesh": mname,
                        "contype": "0",
                        "conaffinity": "0",
                        "group": "1",
                        "rgba": "0.24 0.25 0.28 1",
                    },
                )
                # Collision mesh for finger segments & palm (contype=0, conaffinity=1 avoids self-collision)
                ET.SubElement(
                    b,
                    "geom",
                    {
                        "name": f"{link_name}_col",
                        "type": "mesh",
                        "mesh": mname,
                        "group": "0",
                        "contype": "0",
                        "conaffinity": "1",
                        "condim": "4",
                        "friction": "2.2 0.15 0.005",
                        "solref": "0.01 0.6",
                    },
                )
            elif bx is not None:
                # Fingertip end-link marker + tactile pad sphere
                ET.SubElement(
                    b,
                    "geom",
                    {
                        "name": f"{link_name}_vis",
                        "type": "sphere",
                        "size": "0.005",
                        "contype": "0",
                        "conaffinity": "0",
                        "group": "1",
                        "rgba": "0.88 0.22 0.22 1",
                    },
                )
                ET.SubElement(
                    b,
                    "geom",
                    {
                        "name": f"{link_name}_pad",
                        "type": "sphere",
                        "size": "0.009",
                        "group": "0",
                        "contype": "0",
                        "conaffinity": "1",
                        "condim": "4",
                        "friction": "2.5 0.20 0.008",
                        "solref": "0.01 0.5",
                    },
                )

        # Recurse children
        for cj in children_of.get(link_name, []):
            orig = cj.find("origin")
            cpos = orig.attrib.get("xyz", "0 0 0") if orig is not None else "0 0 0"
            crpy_str = orig.attrib.get("rpy", "0 0 0") if orig is not None else "0 0 0"
            crpy = tuple(float(v) for v in crpy_str.split())
            _add_link_body(b, cj.find("child").attrib["link"], cpos, _rpy_to_quat_wxyz(crpy), cj)

    # Exact panda_hx5_right_custom.urdf attachment:
    # hx5_hand_joint: parent="panda_hand", child="hx5_d20_right_base", xyz="0 0 0", rpy="0 -1.57079633 0"
    _add_link_body(rg, "hx5_d20_right_base", "0 0 0", _rpy_to_quat_wxyz((0.0, -math.pi * 0.5, 0.0)), None)

    # Exact camera_joint -> gripper_cam from panda_hx5_right_custom.urdf
    # (xyz="-0.15 -0.1 0", rpy="1.3 -0.3 -1.57"; Calvin GripperCamera looks along +Y with up=-Z -> MuJoCo xyaxes="-1 0 0 0 0 -1")
    cam_joint = next((j for j in children_of.get("panda_hand", []) if j.attrib.get("name") == "camera_joint"), None)
    if cam_joint is not None:
        orig = cam_joint.find("origin")
        cpos = orig.attrib.get("xyz", "-0.15 -0.1 0") if orig is not None else "-0.15 -0.1 0"
        crpy_str = orig.attrib.get("rpy", "1.3 -0.3 -1.57") if orig is not None else "1.3 -0.3 -1.57"
        crpy = tuple(float(v) for v in crpy_str.split())
        cam_body = ET.SubElement(
            rg,
            "body",
            {"name": "gripper_cam", "pos": cpos, "quat": _rpy_to_quat_wxyz(crpy)},
        )
        ET.SubElement(
            cam_body,
            "inertial",
            {"pos": "0 0 0", "mass": "0.05", "diaginertia": "1e-4 1e-4 1e-4"},
        )
        ET.SubElement(
            cam_body,
            "geom",
            {
                "name": "gripper_cam_vis",
                "type": "box",
                "size": "0.04 0.0125 0.005",
                "contype": "0",
                "conaffinity": "0",
                "group": "1",
                "rgba": "0.95 0.95 0.98 1",
            },
        )
        ET.SubElement(
            cam_body,
            "camera",
            {
                "name": "gripper_cam",
                "pos": "0 0 0",
                "xyaxes": "-1 0 0 0 0 -1",
                "fovy": "75",
            },
        )

    # Sort actuators in canonical finger_r_joint1..20 order
    ordered_joints.sort(key=lambda t: int(t[0].replace("finger_r_joint", "")))
    for jname, lo, hi in ordered_joints:
        ET.SubElement(
            actuator,
            "position",
            {
                "name": f"act_{jname}",
                "joint": jname,
                "ctrllimited": "true",
                "ctrlrange": f"{lo:.4f} {hi:.4f}",
                "kp": "35",
                "forcelimited": "true",
                "forcerange": "-12 12",
            },
        )

    sensor = ET.SubElement(mj, "sensor")
    ET.SubElement(sensor, "force", {"name": "force_ee", "site": "ft_frame"})
    ET.SubElement(sensor, "torque", {"name": "torque_ee", "site": "ft_frame"})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(mj, space="  ")
    ET.ElementTree(mj).write(out_path, encoding="utf-8", xml_declaration=False)
    return out_path


class RobotisHX5Gripper(GripperModel):
    """20-DOF Robotis HX5-D20 Right Hand for robosuite Panda."""

    def __init__(self, idn: int = 0):
        xml_path = build_hx5_mjcf()
        super().__init__(str(xml_path), idn=idn)
        # Joint [lo, hi] limits matching act_finger_r_joint1..20 ctrlrange for radian -> [-1, 1] normalization
        self._q_lo = np.array([
            -1.57, -3.14, 0.0, 0.0,
            -0.6, 0.0, 0.0, 0.0,
            -0.6, 0.0, 0.0, 0.0,
            -0.6, 0.0, 0.0, 0.0,
            -0.6, 0.0, 0.0, 0.0,
        ], dtype=np.float64)
        self._q_hi = np.array([
            1.57, 0.0, 1.57, 1.57,
            0.6, 2.0, 1.57, 1.57,
            0.6, 2.0, 1.57, 1.57,
            0.6, 2.0, 1.57, 1.57,
            0.6, 2.0, 1.57, 1.57,
        ], dtype=np.float64)

    def format_action(self, action: np.ndarray) -> np.ndarray:
        """Accepts a 20-D target finger joint angle vector (rad) and normalizes to [-1, 1] for robosuite."""
        q = np.asarray(action, dtype=np.float64).reshape(-1)
        if len(q) != self.dof:
            raise ValueError(f"RobotisHX5Gripper expects {self.dof}-D action, got {len(q)}")
        q_clip = np.clip(q, self._q_lo, self._q_hi)
        norm = 2.0 * (q_clip - self._q_lo) / (self._q_hi - self._q_lo) - 1.0
        self.current_action = np.clip(norm, -1.0, 1.0)
        return self.current_action

    @property
    def init_qpos(self) -> np.ndarray:
        return compute_size_cal2_preshape((0.015, 0.015, 0.060))

    @property
    def dof(self) -> int:
        return 20

    @property
    def _important_geoms(self) -> dict[str, list[str]]:
        return {
            "left_finger": ["finger_r_link4_col", "finger_end_r_link1_pad"],
            "right_finger": ["finger_r_link8_col", "finger_r_link12_col", "finger_end_r_link2_pad", "finger_end_r_link3_pad"],
            "left_fingerpad": ["finger_end_r_link1_pad"],
            "right_fingerpad": ["finger_end_r_link2_pad", "finger_end_r_link3_pad"],
        }


def register_hx5_gripper() -> None:
    GRIPPER_MAPPING["RobotisHX5Gripper"] = RobotisHX5Gripper


register_hx5_gripper()
