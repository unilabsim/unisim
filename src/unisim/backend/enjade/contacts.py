"""Contact queries are cold-bound only when requested."""

from __future__ import annotations

from typing import Any

import numpy as np

from unisim.backend.base import ContactWrenchViews


class ContactProjection:
    def __init__(self, art: Any, assignment: Any):
        self.t = art.t
        self.device = art.device
        if assignment is None:
            assignment = np.arange(art.b)
        # Capture an independent copy, even for a NumPy or CPU Torch input.
        self.assignment = self._ids(assignment).copy()
        self.assignment.flags.writeable = False
        self.query = art.run.bind_contact_wrench(self.assignment)
        self.link_positions = art.pos[:, : art.b]
        self.origins = self.t.from_dlpack(self.query.origins)
        self.views = ContactWrenchViews(
            *(
                self.t.from_dlpack(x)
                for x in (self.query.wrench, self.query.count, self.query.position)
            )
        )
        self.t.cuda.synchronize(self.device)
        self.refresh()
        self.t.cuda.current_stream(self.device).synchronize()

    def _ids(self, assignment: Any) -> np.ndarray:
        if isinstance(assignment, self.t.Tensor):
            assignment = assignment.detach().cpu().numpy()
        ids = np.asarray(assignment)
        if ids.dtype.kind not in "iu":
            raise ValueError("EnJade geom_body requires integer body IDs")
        return ids

    def validate(self, assignment: Any) -> None:
        if not np.array_equal(self.assignment, self._ids(assignment)):
            raise ValueError("EnJade geom_body assignment is already bound")

    def refresh(self) -> None:
        self.origins.copy_(self.link_positions)
        self.query.refresh(stream=self.t.cuda.current_stream(self.device).cuda_stream)
