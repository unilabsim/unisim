"""Cold-bind named link sensors and native analytic plane contacts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from unisim.utils import math as rotation


class Sensors:
    """Publish fixed link-frame observations in the articulation CUDA graph."""

    def __init__(self, art: Any, specs: Mapping[str, Mapping[str, Any]]) -> None:
        self.views: dict[str, Any] = {}
        self._deformables: list[tuple[Any, Any, Any]] = []
        self._links: list[tuple[str, int, Any, float | None, Any]] = []
        slots: list[tuple[int, int]] = []
        names: list[str] = []
        model = art.sim.worlds[0].model
        widths = {"position": 3, "quaternion": 4, "gyro": 3, "upvector": 3, "velocimeter": 3}
        for name, spec in specs.items():
            if not name or name.startswith(("track_", "deformable:", "vertex:")):
                raise ValueError(
                    f"Invalid or reserved EnJade sensor name {name!r}; the "
                    "'track_', 'deformable:' and 'vertex:' prefixes are reserved"
                )
            kind = spec["kind"]
            if kind == "vertex_position":
                if set(spec) != {"kind", "object", "vertex"} or spec["object"] not in art.io.cloth:
                    raise ValueError(f"{name} requires a named object and a vertex")
                vertices = art.io.cloth[spec["object"]]["positions"]
                vertex = spec["vertex"]
                if type(vertex) is not int or not 0 <= vertex < vertices.shape[1]:
                    raise ValueError(f"{name} vertex index is out of range")
                self.views[name] = vertices[:, vertex]
                continue
            if kind == "deformable":
                if set(spec) != {"kind", "object"} or spec["object"] not in art.io.cloth:
                    raise ValueError(f"{name} requires a named cloth or solid")
                data = art.io.cloth[spec["object"]]
                out = self.views[name] = art.empty(art.n, 12)
                self._deformables.append((data["positions"], data["velocities"], out))
                continue
            link = spec["link"]
            index = art.links.index(link)
            allowed = {"kind", "link"}
            if kind == "plane_contact":
                allowed.update(("primitive", "plane"))
                body_id = model.body_id(link)
                body = model.bodies[body_id]
                plane, primitive = spec.get("plane", 0), spec["primitive"]
                if (
                    not body.analytic_only
                    or type(plane) is not int
                    or type(primitive) is not int
                    or not 0 <= plane < len(model.planes)
                    or not 0 <= primitive < len(body.primitives)
                    or body.primitives[primitive].plane_samples() != 1
                ):
                    raise ValueError(
                        f"{name} requires a sphere on an analytic body and a valid plane"
                    )
                # EnJade stores dense plane slots in primitive/sample order.
                start = model.soft_vertex_count + sum(b.slot_count for b in model.bodies[:body_id])
                slot = start + sum(p.plane_samples() for p in body.primitives[:primitive])
                slots.append((plane, slot))
                names.append(name)
            elif kind in widths:
                offset = None
                cutoff = None
                if kind in ("position", "velocimeter"):
                    allowed.add("offset")
                    local = np.asarray(spec.get("offset", (0, 0, 0)), dtype=np.float32)
                    if local.shape != (3,) or not np.isfinite(local).all():
                        raise ValueError(f"{name} requires a finite link offset")
                    offset = art.tensor(local)
                if kind == "gyro" and "cutoff" in spec:
                    allowed.add("cutoff")
                    cutoff = float(spec["cutoff"])
                    if not np.isfinite(cutoff) or cutoff <= 0:
                        raise ValueError(f"{name} requires a positive gyro cutoff")
                out = self.views[name] = art.empty(art.n, widths[kind])
                self._links.append((kind, index, offset, cutoff, out))
            else:
                raise ValueError(f"Unknown EnJade sensor kind {kind!r}")
            if set(spec) - allowed:
                raise ValueError(f"Unsupported settings for {name}: {set(spec) - allowed}")

        self._active: list[Any] = []
        if slots:
            self._active = [
                art.t.from_dlpack(
                    w.contact_snapshot(device="cuda", forces_only=True)["plane_active"]
                )
                for w in art.sim.worlds
            ]
            self._planes, self._slots = art.t.tensor(slots, device=art.device).T
            self._found = art.empty(art.n, len(slots))
            for i, name in enumerate(names):
                self.views[name] = self._found[:, i : i + 1]

    def publish(self, art: Any) -> None:
        """Record once alongside the existing maximal-coordinate body readout."""
        for positions, velocities, out in self._deformables:
            out[:, :3].copy_(positions.mean(dim=1))
            out[:, 3:6].copy_(velocities.mean(dim=1))
            out[:, 6:9].copy_(positions.amin(dim=1))
            out[:, 9:].copy_(positions.amax(dim=1))
        for kind, i, offset, cutoff, out in self._links:
            q = art.quat[:, i]
            if kind == "gyro":
                value = rotation.quat_apply_inverse(q, art.ang[:, i])
                if cutoff is not None:
                    value = value.clamp(-cutoff, cutoff)
            elif kind == "upvector":
                value = rotation.matrix_from_quat(q)[..., 2]
            elif kind == "quaternion":
                value = q
            else:
                r = rotation.quat_apply(q, offset)
                if kind == "position":
                    value = art.pos[:, i] + r
                else:
                    v = art.lin[:, i] + art.t.linalg.cross(art.ang[:, i], r)
                    value = rotation.quat_apply_inverse(q, v)
            out.copy_(value)
        if self._active:
            flags = art.t.stack(self._active)
            self._found.copy_(flags[:, self._planes, self._slots] != 0)
