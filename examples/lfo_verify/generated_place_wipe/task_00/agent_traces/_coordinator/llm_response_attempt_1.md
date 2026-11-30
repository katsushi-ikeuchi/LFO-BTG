```python
from gap.builder import WorkflowSpec, START

spec = WorkflowSpec(
    name="wipe_table_with_sponge",
    description=(
        "Lower the held sponge straight down onto the table until contact "
        "force is detected, then wipe across the table surface while "
        "maintaining normal contact force."
    ),
)

# 1. Declare subgraphs.

# The sponge is already held at task start; no grasp/perception step is
# needed, but the downstream lfo-place-nc-pc skill requires the current
# end-effector pose as input. No catalog skill produces this in isolation,
# so we invent a minimal generated skill that reads it off the robot.
spec.declare_subgraph(
    "get_ee_pose_sg",
    skill="get-current-ee-pose",
    generated=True,
    description="Read the current end-effector pose of the arm holding the sponge",
    inputs={},
    outputs={"ee_pose_before": "Se3Pose"},
    exit_success_values=["ready"],
    on_error="failed",
)

spec.declare_subgraph(
    "lower_sponge_sg",
    skill="lfo-place-nc-pc",
    description="Lower the held sponge straight down onto the table until contact force is detected",
    inputs={"ee_pose_before": "Se3Pose"},
    outputs={"contact_pose": "Se3Pose", "peak_force_n": "float"},
    exit_success_values=["contacted"],
    on_error="failed",
)

spec.declare_subgraph(
    "wipe_table_sg",
    skill="lfo-wipe-pc1-pc1",
    description="Wipe the held sponge across the table surface while maintaining normal contact force",
    inputs={"contact_pose": "Se3Pose"},
    outputs={"ee_pose_after": "Se3Pose", "mean_normal_force_n": "float"},
    exit_success_values=["wiped"],
    on_error="failed",
)

# 2. Place the top-level subgraph nodes.
spec.add_subgraph_node("get_ee_pose_sg", ref="get_ee_pose_sg")
spec.add_subgraph_node("lower_sponge_sg", ref="lower_sponge_sg")
spec.add_subgraph_node("wipe_table_sg", ref="wipe_table_sg")

# 3. End nodes.
spec.add_end("done", status="success")
spec.add_end(
    "abort",
    status="failure",
    recovery=[
        {"tool": "robot.open_gripper", "inputs": {}},
        {"tool": "robot.go_home", "inputs": {}},
    ],
)

# 4. Wiring.
spec.add_edge(START, "get_ee_pose_sg")

spec.add_conditional_edges(
    "get_ee_pose_sg",
    {"ready": "lower_sponge_sg", "failed": "abort"},
    router_field="exit",
)

spec.add_conditional_edges(
    "lower_sponge_sg",
    {"contacted": "wipe_table_sg", "failed": "abort"},
    router_field="exit",
)

spec.add_conditional_edges(
    "wipe_table_sg",
    {"wiped": "done", "failed": "abort"},
    router_field="exit",
)
```