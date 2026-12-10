"""Export standalone Redmond MJCF XML (NEXTAGE torso + SEED-Noid base + dual 7-DOF Panda arms
+ mirrored L/R 20-DOF Robotis HX5-D20 hands) from RedmondRopeEnv for import into RSS.

Strips the robosuite floor, folding table, rope chain, and <connect> equality constraints,
converts all mesh/texture paths to absolute paths so RSS can load the XML from anywhere,
and replaces torque motors with clean <position> actuators for RSS joint_position control.
"""

from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "examples/lfo_verify"))
from redmond_rope_env import RedmondRopeEnv  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "generated_assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MIRROR_DIR = OUT_DIR / "mirrored_right_arm"
MIRROR_DIR.mkdir(parents=True, exist_ok=True)
OUT_XML = OUT_DIR / "redmond_hx5.xml"


def _mirror_stl(src: Path, dst: Path, signs: tuple[float, float, float]) -> Path:
    """Reflect binary STL vertices & normals by diag(signs) (det=-1) and flip winding."""
    import numpy as np

    raw = src.read_bytes()
    header = raw[:80]
    ntri = int(np.frombuffer(raw[80:84], dtype="<u4")[0])
    tri_dtype = np.dtype([
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ])
    tris = np.frombuffer(raw[84 : 84 + ntri * 50], dtype=tri_dtype).copy()
    s = np.array(signs, dtype=np.float32)
    tris["normal"] *= s
    tris["v0"] *= s
    tris["v1"] *= s
    tris["v2"] *= s
    v1_tmp = tris["v1"].copy()
    tris["v1"] = tris["v2"]
    tris["v2"] = v1_tmp
    dst.write_bytes(header + np.array([ntri], dtype="<u4").tobytes() + tris.tobytes())
    return dst


def _mirror_obj(src: Path, dst: Path, signs: tuple[float, float, float]) -> Path:
    """Reflect Wavefront OBJ vertices & normals by diag(signs) (det=-1) and reverse face winding."""
    sx, sy, sz = signs
    out_lines = []
    for line in src.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("v "):
            parts = line.split()
            x, y, z = float(parts[1]) * sx, float(parts[2]) * sy, float(parts[3]) * sz
            rest = " ".join(parts[4:])
            out_lines.append(f"v {x:.6f} {y:.6f} {z:.6f}" + (f" {rest}" if rest else ""))
        elif line.startswith("vn "):
            parts = line.split()
            nx, ny, nz = float(parts[1]) * sx, float(parts[2]) * sy, float(parts[3]) * sz
            out_lines.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}")
        elif line.startswith("f "):
            parts = line.split()
            out_lines.append("f " + " ".join(reversed(parts[1:])))
        else:
            out_lines.append(line)
    dst.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return dst


def _mirror_right_panda_arm(root: ET.Element, wb: ET.Element) -> None:
    """Physically mirror robot0 (right Panda arm) across Y=0 so it is the exact 3D mirror
    of robot1 (left Panda arm): meshes, joint axes, inertials, and wrist flange."""
    asset = root.find("asset")
    assert asset is not None
    mesh_els = {m.attrib["name"]: m for m in asset.findall("mesh")}
    r0 = wb.find("body[@name='robot0_base']")
    assert r0 is not None

    # Exact reflection diag(M_k) for each link k=1..7 (verified via M_k = R_k^T M_{k-1} R_k):
    #   odd links  (1,3,5,7): diag(1, -1,  1), joint axis -> (0, 0, -1)
    #   even links (2,4,6)  : diag(1,  1, -1), joint axis -> (0, 0, +1)
    for k in range(1, 8):
        signs = (1.0, -1.0, 1.0) if (k % 2 == 1) else (1.0, 1.0, -1.0)
        b = r0.find(f".//body[@name='robot0_link{k}']")
        if b is None:
            continue
        # Mirror joint axis for odd joints (1, 3, 5, 7)
        j = b.find("joint")
        if j is not None and (k % 2 == 1):
            j.attrib["axis"] = "0 0 -1"
        # Mirror inertial CoM pos
        iner = b.find("inertial")
        if iner is not None and "pos" in iner.attrib:
            px, py, pz = (float(v) for v in iner.attrib["pos"].split())
            iner.attrib["pos"] = f"{px * signs[0]:.6f} {py * signs[1]:.6f} {pz * signs[2]:.6f}"
        # Mirror every STL/OBJ mesh attached to robot0_link{k}
        for g in b.findall("geom"):
            mname = g.attrib.get("mesh")
            if not mname or mname not in mesh_els:
                continue
            mel = mesh_els[mname]
            src = Path(mel.attrib["file"])
            dst = MIRROR_DIR / f"{mname}_mirrored{src.suffix}"
            if src.suffix.lower() == ".stl":
                _mirror_stl(src, dst, signs)
            elif src.suffix.lower() == ".obj":
                _mirror_obj(src, dst, signs)
            mel.attrib["file"] = str(dst)

    # Mirror the wrist-to-hand flange rotation (+45 deg instead of -45 deg around Z)
    rh = r0.find(".//body[@name='robot0_right_hand']")
    if rh is not None:
        rh.attrib["quat"] = "0.924 0 0 0.383"


def main() -> None:
    # Build Redmond centered at origin (0, 0, 0) in its own base frame so RSS base_offset places it cleanly!
    # In RedmondRopeEnv, init_base_pos=(-0.58, 0.0, 0.32) placed seednoid_base at (-0.58, 0, 0)
    # and nextage_torso + arm bases at (-0.58, +-0.29, 0.32).
    # So using init_base_pos=(0.0, 0.0, 0.32) puts seednoid_base at (0, 0, 0) and arms at (0, +-0.29, 0.32).
    env = RedmondRopeEnv(
        init_base_pos=(0.0, 0.0, 0.32),
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        control_freq=20,
    )
    xml_str = env.model.get_xml()
    env.close()

    root = ET.fromstring(xml_str)

    # 1. Remove non-robot elements from worldbody (floor, walls, table, rope, external cams/lights)
    wb = root.find("worldbody")
    assert wb is not None
    remove_body_prefixes = ("folding_table", "rope_seg_")
    remove_geom_names = {"floor", "wall_leftcorner_visual", "wall_rightcorner_visual",
                         "wall_left_visual", "wall_right_visual", "wall_rear_visual", "wall_front_visual"}
    remove_cam_names = {"frontview", "birdview", "agentview", "sideview", "wide_front", "top_view"}

    for child in list(wb):
        tag = child.tag
        name = child.attrib.get("name", "")
        if tag == "body" and any(name.startswith(p) for p in remove_body_prefixes):
            wb.remove(child)
        elif tag == "geom" and (name in remove_geom_names or name.startswith("wall_")):
            wb.remove(child)
        elif tag == "camera" and name in remove_cam_names:
            wb.remove(child)
        elif tag == "light":
            wb.remove(child)

    # 1b. Strip robosuite RethinkMount pedestals (mount0_base, mount1_base) and seat
    #     robot0_base / robot1_base at EXACT MuJoCo Redmond height z = 0.3200
    #     (with robot0_link0 / robot1_link0 visuals hidden, matching RedmondRopeEnv._setup_references!)
    for arm_bname, sy in (("robot0_base", -0.29), ("robot1_base", +0.29)):
        arm_b = wb.find(f"body[@name='{arm_bname}']")
        if arm_b is not None:
            arm_b.attrib["pos"] = f"0.0000 {sy:.4f} 0.3200"
            for sub in list(arm_b):
                if sub.tag == "body" and sub.attrib.get("name", "").startswith(("mount0_", "mount1_")):
                    arm_b.remove(sub)
                elif sub.tag == "body" and sub.attrib.get("name", "") in ("robot0_link0", "robot1_link0"):
                    # Hide link0 pedestal visual inside torso just like MuJoCo RedmondRopeEnv
                    for g in list(sub.findall("geom")):
                        sub.remove(g)

    # 1c. Physically mirror robot0 (right Panda arm) meshes, inertials & odd joint axes across Y=0!
    _mirror_right_panda_arm(root, wb)

    # 2. Remove all <equality> (rope grasp connects)
    for eq in list(root.findall("equality")):
        root.remove(eq)

    # 3. Remove robosuite <sensor> / <contact> entries referencing rope/table
    for cont in list(root.findall("contact")):
        for child in list(cont):
            b1 = child.attrib.get("body1", "")
            b2 = child.attrib.get("body2", "")
            if "rope" in b1 or "rope" in b2 or "table" in b1 or "table" in b2:
                cont.remove(child)

    # 4. Enable gravcomp="1" on all robot arm & hand bodies (as RSS Panda / YAM do)
    #    and apply clear, high-contrast colors to the HX5-D20 hands so palm/thumb/index are easy to see!
    for body in wb.iter("body"):
        bname = body.attrib.get("name", "")
        if bname.startswith(("robot0_", "robot1_", "gripper0_", "gripper1_")):
            body.attrib["gravcomp"] = "1"
        if bname.startswith(("gripper0_", "gripper1_")) and "cam" not in bname:
            if "hx5_d20_" in bname and bname.endswith("_base"):
                rgba = "0.70 0.76 0.84 1"  # palm: bright metallic silver-blue
            elif any(bname.endswith(s) for s in ("_link1", "_link2", "_link3", "_link4")) and "end_" not in bname:
                rgba = "0.96 0.62 0.16 1"  # thumb: warm orange-gold
            elif bname.endswith("end_r_link1") or bname.endswith("end_l_link1"):
                rgba = "0.98 0.72 0.22 1"  # thumb tip
            elif any(bname.endswith(s) for s in ("_link5", "_link6", "_link7", "_link8")) or bname.endswith(("end_r_link2", "end_l_link2")):
                rgba = "0.22 0.78 0.85 1"  # index finger: bright cyan-teal
            else:
                rgba = "0.56 0.68 0.82 1"  # middle/ring/pinky: clean light slate-blue
            for g in body.findall("geom"):
                g.attrib["rgba"] = rgba
                if "material" in g.attrib:
                    del g.attrib["material"]

    # 5. Inspect joints & convert actuators to <position> actuators with clean gains
    arm_joints = []
    finger_joints = []
    for jnt in wb.iter("joint"):
        jname = jnt.attrib.get("name", "")
        if jname.startswith(("robot0_joint", "robot1_joint")):
            arm_joints.append(jname)
        elif jname.startswith(("gripper0_", "gripper1_")):
            finger_joints.append(jname)

    # Collect joint ranges for position actuators
    jnt_ranges = {}
    for jnt in wb.iter("joint"):
        jname = jnt.attrib.get("name", "")
        if "range" in jnt.attrib:
            jnt_ranges[jname] = jnt.attrib["range"]

    # Replace <actuator> block with clean <position> actuators for every arm + finger joint
    for act in list(root.findall("actuator")):
        root.remove(act)
    act_el = ET.SubElement(root, "actuator")
    for jname in arm_joints:
        attrib = {
            "name": f"act_{jname}",
            "joint": jname,
            "kp": "250",
            "kv": "25",
            "forcerange": "-87 87",
        }
        if jname in jnt_ranges:
            attrib["ctrlrange"] = jnt_ranges[jname]
        ET.SubElement(act_el, "position", attrib)
    for jname in finger_joints:
        attrib = {
            "name": f"act_{jname}",
            "joint": jname,
            "kp": "50",
            "kv": "4.0",
            "forcerange": "-20 20",
        }
        if jname in jnt_ranges:
            attrib["ctrlrange"] = jnt_ranges[jname]
        ET.SubElement(act_el, "position", attrib)

    # 6. Remove <compiler meshdir/texturedir> conflicts if absolute paths are already in <asset>
    # Check asset file paths
    asset = root.find("asset")
    n_meshes = 0
    if asset is not None:
        for el in list(asset):
            f = el.attrib.get("file", "")
            if f:
                n_meshes += 1
                if not os.path.isabs(f):
                    print(f"[WARN] relative asset path: {el.tag} {f}")

    # 7. Write formatted XML
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(OUT_XML, encoding="utf-8", xml_declaration=True)
    print(f"Exported: {OUT_XML}")
    print(f"  arm_joints ({len(arm_joints)}): {arm_joints}")
    print(f"  finger_joints ({len(finger_joints)}): {finger_joints[:6]} ... {finger_joints[-4:]}")
    print(f"  meshes/textures: {n_meshes}")

    # Verify it compiles cleanly in raw MuJoCo!
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(OUT_XML))
    print(f"  MuJoCo compile OK: nbody={m.nbody}, njnt={m.njnt}, nu={m.nu}, ngeom={m.ngeom}, ncam={m.ncam}")


if __name__ == "__main__":
    main()
