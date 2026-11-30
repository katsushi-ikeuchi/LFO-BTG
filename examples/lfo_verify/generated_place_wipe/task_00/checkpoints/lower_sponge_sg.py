"""Auto-generated checkpoint sidecar for subgraph `lower_sponge_sg`.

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
sg = Subgraph(name='lower_sponge_sg', skill='lfo-place-nc-pc')
sg.add_input('ee_pose_before', type_name='Se3Pose')
sg.add_node('place_until_contact', type='script', script='scripts/lower_sponge_sg/place_until_contact.py', inputs={'ee_pose_before': Ref('in.ee_pose_before'), 'arm_id': 0, 'attach_dir': [0.0, 0.0, -1.0], 'force_threshold_n': 2.5, 'force_limit_n': 20.0, 'speed_m_s': 0.02, 'max_distance_m': 0.1, 'control_dt': 0.02})
sg.add_exit('contacted')
sg.add_edge(START, 'place_until_contact')
sg.add_edge('place_until_contact', 'contacted')
sg.add_edge('contacted', END)
sg.set_outputs(contact_pose=Ref('place_until_contact.contact_pose'), peak_force_n=Ref('place_until_contact.peak_force_n'))
sg.set_on_error('failed')

sg.add_checkpoint('peak_force_in_expected_band', predicate=lambda w, o: 2.0 < o['peak_force_n'] < 22.0, diagnostics=lambda w, o: {'peak_force_n': float(o['peak_force_n'])}, rationale='peak_force_n exceeds the 2.5N contact threshold and stays below the 20N safety limit, confirming contact was actually detected', validate=True)
sg.add_checkpoint('contact_pose_matches_robot_ee', predicate=lambda w, o: abs(o['contact_pose']['position']['x'] - w.robot().ee_position[0]) < 0.03 and abs(o['contact_pose']['position']['y'] - w.robot().ee_position[1]) < 0.03 and (abs(o['contact_pose']['position']['z'] - w.robot().ee_position[2]) < 0.03), diagnostics=lambda w, o: {'contact_pose_z': float(o['contact_pose']['position']['z']), 'robot_ee_z': float(w.robot().ee_position[2])}, rationale="contact_pose reported at the moment of contact matches the robot's actual ee pose (proprioceptive readout, same frame)", validate=False)
sg.add_checkpoint('sponge_resting_on_table', predicate=lambda w: w.body('sponge').is_on(w.body('table'), tol_m=0.05), rationale="after lowering to contact, the sponge's AABB overlaps the table surface", validate=False)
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
