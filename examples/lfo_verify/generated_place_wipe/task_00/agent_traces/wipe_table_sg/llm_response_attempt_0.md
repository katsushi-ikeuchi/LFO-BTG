```python
from gap.builder import Subgraph, Ref, START, END

sg = Subgraph(name="wipe_table_sg", skill="lfo-wipe-pc1-pc1")

sg.add_input("contact_pose", type_name="Se3Pose")

sg.add_node(
    "wipe_surface",
    type="script",
    script="scripts/wipe_surface.py",
    inputs={
        "contact_pose": Ref("in.contact_pose"),
        "arm_id": 0,
        "wipe_dir": [0.0, 1.0, 0.0],
        "surface_normal": [0.0, 0.0, 1.0],
    },
)

# Success marker.
sg.add_exit("wiped")
# Additional terminal outcome (contact lost) — not a declared success value,
# not the on_error symbol either; a plain noop terminal per the skill contract.
sg.add_node("detached", type="noop")

sg.add_edge(START, "wipe_surface")
sg.add_conditional_edges(
    "wipe_surface",
    {"wiped": "wiped", "detached": "detached"},
    router_field="route",
)
sg.add_edge("wiped", END)
sg.add_edge("detached", END)

sg.set_outputs(
    ee_pose_after=Ref("wipe_surface.ee_pose_after"),
    mean_normal_force_n=Ref("wipe_surface.mean_normal_force_n"),
)

sg.set_on_error("failed")
```