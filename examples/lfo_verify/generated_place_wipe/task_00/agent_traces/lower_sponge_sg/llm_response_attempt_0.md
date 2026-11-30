```python
from gap.builder import Subgraph, Ref, START, END

sg = Subgraph(name="lower_sponge_sg", skill="lfo-place-nc-pc")

sg.add_input("ee_pose_before", type_name="Se3Pose")

sg.add_node(
    "place_until_contact",
    type="script",
    script="scripts/lower_sponge_sg/place_until_contact.py",
    inputs={
        "ee_pose_before": Ref("in.ee_pose_before"),
        "arm_id": 0,
        "attach_dir": [0.0, 0.0, -1.0],
        "force_threshold_n": 2.5,
        "force_limit_n": 20.0,
        "speed_m_s": 0.02,
        "max_distance_m": 0.1,
        "control_dt": 0.02,
    },
)

sg.add_exit("contacted")

sg.add_edge(START, "place_until_contact")
sg.add_edge("place_until_contact", "contacted")
sg.add_edge("contacted", END)

sg.set_outputs(
    contact_pose=Ref("place_until_contact.contact_pose"),
    peak_force_n=Ref("place_until_contact.peak_force_n"),
)

sg.set_on_error("failed")
```