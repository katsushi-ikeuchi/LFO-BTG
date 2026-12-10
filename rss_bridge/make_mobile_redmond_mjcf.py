"""Wrap our physically mirrored, colored-HX5-D20 Redmond MJCF inside a 3-DOF mobile base
(`base_slide_x`, `base_slide_y`, `base_slide_z`) so `base.move_delta` works natively in RSS!
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

ASSET_DIR = Path(__file__).resolve().parent / "generated_assets"
SRC = ASSET_DIR / "redmond_hx5.xml"
DST = ASSET_DIR / "redmond_hx5_mobile.xml"


def main() -> None:
    tree = ET.parse(SRC)
    root = tree.getroot()
    wb = root.find("worldbody")
    assert wb is not None

    # Wrap all top-level robot bodies inside 3 nested 1-DOF slide bodies
    # (world_anchor -> slide_x -> slide_y -> mobile_base) so Newton keeps fast LM IK!
    top_bodies = list(wb.findall("body"))
    anchor = ET.Element("body", {"name": "world_anchor", "pos": "0 0 0"})
    ET.SubElement(anchor, "inertial", {"pos": "0 0 0", "mass": "1.0", "diaginertia": "0.1 0.1 0.1"})

    bx = ET.SubElement(anchor, "body", {"name": "mobile_base_x", "pos": "0 0 0"})
    ET.SubElement(bx, "inertial", {"pos": "0 0 0", "mass": "2.0", "diaginertia": "0.1 0.1 0.1"})
    ET.SubElement(bx, "joint", {"name": "base_slide_x", "type": "slide", "axis": "1 0 0", "range": "-2.5 2.5", "damping": "20.0"})

    by = ET.SubElement(bx, "body", {"name": "mobile_base_y", "pos": "0 0 0"})
    ET.SubElement(by, "inertial", {"pos": "0 0 0", "mass": "2.0", "diaginertia": "0.1 0.1 0.1"})
    ET.SubElement(by, "joint", {"name": "base_slide_y", "type": "slide", "axis": "0 1 0", "range": "-2.5 2.5", "damping": "20.0"})

    bz = ET.SubElement(by, "body", {"name": "mobile_base_z", "pos": "0 0 0"})
    ET.SubElement(bz, "inertial", {"pos": "0 0 0", "mass": "2.0", "diaginertia": "0.1 0.1 0.1"})
    ET.SubElement(bz, "joint", {"name": "base_slide_z", "type": "slide", "axis": "0 0 1", "range": "-0.5 1.0", "damping": "20.0"})

    mobile = ET.SubElement(bz, "body", {"name": "mobile_base", "pos": "0 0 0"})
    ET.SubElement(mobile, "inertial", {"pos": "0 0 0.2", "mass": "10.0", "diaginertia": "1.0 1.0 1.0"})
    ET.SubElement(mobile, "joint", {"name": "base_yaw", "type": "hinge", "axis": "0 0 1", "range": "-3.1416 3.1416", "damping": "15.0"})

    for b in top_bodies:
        wb.remove(b)
        mobile.append(b)
    wb.append(anchor)

    act = root.find("actuator")
    assert act is not None
    base_specs = [
        ("base_slide_x", "80000", "6000", "-6000 6000"),
        ("base_slide_y", "80000", "6000", "-6000 6000"),
        ("base_slide_z", "80000", "6000", "-6000 6000"),
        ("base_yaw", "30000", "2500", "-2000 2000"),
    ]
    for idx, (jn, kp, kv, fr) in enumerate(base_specs):
        el = ET.Element(
            "position",
            {
                "name": f"act_{jn}",
                "joint": jn,
                "kp": kp,
                "kv": kv,
                "forcerange": fr,
            },
        )
        act.insert(idx, el)

    # Give wrist joint7 ample roll room so left-arm yaw alignment never hits the -2.897 rad stop
    for j in root.iter("joint"):
        if j.get("name") in ("robot0_joint7", "robot1_joint7"):
            j.set("range", "-4.20 4.20")
    for pos_act in act.findall("position"):
        if pos_act.get("joint") in ("robot0_joint7", "robot1_joint7"):
            pos_act.set("ctrlrange", "-4.20 4.20")

    # Keep symmetric kp=58, kv=4.5 across left/right HX5-D20 fingers (gentle contact, firm hold)
    for pos_act in act.findall("position"):
        an = pos_act.get("name", "")
        if "gripper1_finger_l" in an:
            pos_act.set("kp", "58")
            pos_act.set("kv", "4.5")
            pos_act.set("forcerange", "-25 25")

    # Recolor HX5-D20 hands so NO finger triggers the blue-peg RGB detector (b > 130 & b - r > 60)
    # Palm: warm silver-gray, Thumb: warm orange, Index: emerald green, Middle/Ring/Pinky: light gray
    for g in root.iter("geom"):
        gn = g.get("name", "")
        if "hx5_d20" in gn:
            g.set("rgba", "0.78 0.78 0.79 1")
        elif "finger_" in gn or "finger_end_" in gn:
            # Thumb links: link1..4 or end_link1
            if any(k in gn for k in ("link1_", "link2_", "link3_", "link4_", "end_r_link1", "end_l_link1")):
                g.set("rgba", "0.96 0.62 0.16 1")
            # Index links: link5..8 or end_link2
            elif any(k in gn for k in ("link5_", "link6_", "link7_", "link8_", "end_r_link2", "end_l_link2")):
                g.set("rgba", "0.36 0.78 0.42 1")
            else:
                g.set("rgba", "0.72 0.72 0.74 1")
        else:
            # Neutralize cyan/teal SEED-Noid chassis accents so ONLY the blue peg triggers (b>130 & b-r>60)
            rgba = g.get("rgba")
            if rgba:
                vals = [float(x) for x in rgba.split()]
                if len(vals) >= 3 and (vals[2] - vals[0]) > 0.15:
                    g.set("rgba", "0.22 0.24 0.27 1")

    ET.indent(tree, space="  ")
    tree.write(DST, encoding="utf-8", xml_declaration=True)
    print(f"Wrote {DST} (wrapped {len(top_bodies)} top-level bodies)")


if __name__ == "__main__":
    main()
