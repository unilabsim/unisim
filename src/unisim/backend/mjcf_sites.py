"""Cold-path MJCF site bindings shared by adapters projecting rigid transforms."""

from __future__ import annotations

from typing import Any

import numpy as np


def world_site_positions(
    mj: Any, model: Any, *, include_sites: bool = False, require_all: bool = True
) -> dict[str, tuple[int, np.ndarray]]:
    """Resolve world-frame position names to body IDs and local site offsets.

    A partial projection exposes only named, supported sensors. A complete
    projection also gives unnamed sensors an index and rejects unsupported ones.
    """
    aliases: dict[str, int] = {}
    if include_sites:
        aliases.update({model.site(i).name: i for i in range(model.nsite) if model.site(i).name})
    for i in range(model.nsensor):
        kind = mj.mjtSensor(int(model.sensor_type[i]))
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_SENSOR, i)
        if (
            kind != mj.mjtSensor.mjSENS_FRAMEPOS
            or model.sensor_objtype[i] != mj.mjtObj.mjOBJ_SITE
            or model.sensor_refid[i] >= 0
        ):
            if require_all:
                label = name or f"#{i}"
                raise NotImplementedError(
                    f"Cannot project MJCF sensor {label!r} of kind {kind.name}. "
                    "Only world-frame framepos site sensors are supported."
                )
            continue
        if not name and not require_all:
            continue
        name = name or f"#{i}"
        site = int(model.sensor_objid[i])
        if aliases.setdefault(name, site) != site:
            raise ValueError(f"Conflicting MJCF site and sensor bindings for {name!r}")
    return {
        name: (int(model.site_bodyid[site]), np.asarray(model.site_pos[site]))
        for name, site in aliases.items()
    }
