Since the tool-calling environment is returning errors for all tool invocations right now, I'll proceed directly with authoring the subgraph and its inline script myself, per the generated-skill rules (inline scripts are the primary implementation surface for invented skills).

```python
from gap.builder import Subgraph, Ref, START, END

sg = Subgraph(name="get_ee_pose_sg", skill="get-current-ee-pose")

sg.add_node("observe", type="tool", tool="robot.get_observation")
sg.add_node("select_holding_arm", type="script",
            script="scripts/get_ee_pose_sg/select_holding_arm.py",
            inputs={"arms": Ref("observe.arms")})

sg.add_exit("ready")

sg.add_edge(START, "observe")
sg.add_edge("observe", "select_holding_arm")
sg.add_edge("select_holding_arm", "ready")
sg.add_edge("ready", END)

sg.set_outputs(ee_pose_before=Ref("select_holding_arm.ee_pose_before"))

sg.set_on_error("failed")
```

```python:scripts/get_ee_pose_sg/select_holding_arm.py
from typing import TypedDict

from gap import NodeContext
from gap_core.types import Se3Pose


class Output(TypedDict):
    ee_pose_before: Se3Pose


def run(ctx: NodeContext, arms: list) -> Output:
    if not arms:
        raise RuntimeError("no arm states in observation; cannot determine which arm holds the sponge")

    # Heuristic: the arm currently holding an object has its gripper closed,
    # i.e. the lowest gripper_fraction among all arms in the observation.
    holding_arm = min(arms, key=lambda a: a["gripper_fraction"])

    return {"ee_pose_before": holding_arm["ee_pose"]}
```