"""Auto-generated checkpoint sidecar for subgraph `get_ee_pose_sg`.

Do not edit. The original builder block is preserved verbatim
below so the harness can re-exec it and capture predicate
lambdas with their original closure cells.
"""

from __future__ import annotations

import math

import numpy as np

from gap.builder import Subgraph, Ref, START, END
from gap.runtime.verify import Checkpoint as _Checkpoint

# --- original builder block ---
from gap.builder import Subgraph, Ref, START, END
sg = Subgraph(name='get_ee_pose_sg', skill='get-current-ee-pose')
sg.add_node('observe', type='tool', tool='robot.get_observation')
sg.add_node('select_holding_arm', type='script', script='scripts/get_ee_pose_sg/select_holding_arm.py', inputs={'arms': Ref('observe.arms')})
sg.add_exit('ready')
sg.add_edge(START, 'observe')
sg.add_edge('observe', 'select_holding_arm')
sg.add_edge('select_holding_arm', 'ready')
sg.add_edge('ready', END)
sg.set_outputs(ee_pose_before=Ref('select_holding_arm.ee_pose_before'))
sg.set_on_error('failed')

sg.add_checkpoint('ee_pose_before_matches_robot', predicate=lambda w, o: abs(o['ee_pose_before']['position']['x'] - w.robot().ee_position[0]) < 0.03 and abs(o['ee_pose_before']['position']['y'] - w.robot().ee_position[1]) < 0.03 and (abs(o['ee_pose_before']['position']['z'] - w.robot().ee_position[2]) < 0.03), diagnostics=lambda w, o: {'reported': [float(o['ee_pose_before']['position']['x']), float(o['ee_pose_before']['position']['y']), float(o['ee_pose_before']['position']['z'])], 'actual': [float(v) for v in w.robot().ee_position]}, rationale="ee_pose_before reported by the observation node matches the robot's actual ee_position within 3cm per axis", validate=True)
sg.add_checkpoint('sponge_in_hand', predicate=lambda w: w.body('sponge').is_grasped(), rationale='sponge should already be held before the lowering phase begins', validate=False)
# --- end original builder block ---

CHECKPOINTS: list[_Checkpoint] = [
    _Checkpoint(
        name=_c.name,
        subgraph=sg.name,
        predicate=_c.predicate,
        diagnostics_fn=_c.diagnostics,
        rationale=_c.rationale,
        validate=_c.validate,
        weight=_c.weight,
    )
    for _c in sg._checkpoints
]
