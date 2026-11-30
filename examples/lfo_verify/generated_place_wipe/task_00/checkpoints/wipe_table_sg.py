"""Auto-generated checkpoint sidecar for subgraph `wipe_table_sg`.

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
sg = Subgraph(name='wipe_table_sg', skill='lfo-wipe-pc1-pc1')
sg.add_input('contact_pose', type_name='Se3Pose')
sg.add_node('wipe_surface', type='script', script='scripts/wipe_surface.py', inputs={'contact_pose': Ref('in.contact_pose'), 'arm_id': 0, 'wipe_dir': [0.0, 1.0, 0.0], 'surface_normal': [0.0, 0.0, 1.0]})
sg.add_exit('wiped')
sg.add_exit('detached')
sg.add_edge(START, 'wipe_surface')
sg.add_conditional_edges('wipe_surface', {'wiped': 'wiped', 'detached': 'detached'}, router_field='route')
sg.add_edge('wiped', END)
sg.add_edge('detached', END)
sg.set_outputs(ee_pose_after=Ref('wipe_surface.ee_pose_after'), mean_normal_force_n=Ref('wipe_surface.mean_normal_force_n'))
sg.set_on_error('failed')

sg.add_checkpoint('mean_normal_force_maintained', predicate=lambda w, o: 1.0 < o['mean_normal_force_n'] < 20.0, diagnostics=lambda w, o: {'mean_normal_force_n': float(o['mean_normal_force_n'])}, rationale='mean_normal_force_n stayed within a plausible sustained-contact band (1-20N) throughout the wipe, confirming contact force was maintained rather than lost or excessive', validate=True)
sg.add_checkpoint('sponge_still_on_table_after_wipe', predicate=lambda w: w.body('sponge').is_on_strict(w.body('table'), tol_m=0.05), rationale='sponge is still resting on the table surface (not lifted off or knocked away) after the wipe motion completes', validate=True)
sg.add_checkpoint('sponge_displaced_during_wipe', predicate=lambda w: w.eventually(lambda s: not s.body('sponge').is_settled(speed_thresh=0.08)), rationale='the sponge actually moved (non-zero velocity) at some point during the wipe rather than staying static', validate=False)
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
