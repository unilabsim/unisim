"""Cold-path public ray-scene projections for MuJoCo-family adapters.

The projections select the collision-enabled geometry and attach every geom to
its direct native body. The aliases, geom tables, tags, named-model lookups,
and mesh and heightfield assets come from the shared readers of
:mod:`unisim.backend.mujoco_projection`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..perception.descriptors import SiteFrameDescription, geom_type
from ..perception.ray_query import RayCollisionDescription, RaySceneDescription
from .mujoco_projection import (
    body_aliases,
    geom_alias,
    geom_table,
    geom_tags,
    mesh_assets,
    named_index,
)


def ray_site_frames_from_mujoco_model(
    model: Any, site_names: Sequence[str]
) -> tuple[SiteFrameDescription, ...]:
    """Project named MuJoCo sites to public body-local frames."""

    frames = []
    for raw_name in site_names:
        name = str(raw_name)
        site_id = named_index(model, "site", name)
        body_id = int(model.site_bodyid[site_id])
        frames.append(
            SiteFrameDescription(
                site_name=name,
                body_name=str(model.body(body_id).name),
                pos=np.asarray(model.site_pos[site_id], dtype=np.float64),
                quat=np.asarray(model.site_quat[site_id], dtype=np.float64),
            )
        )
    return tuple(frames)


def _selected_mujoco_axes(
    model: Any, body_names: Sequence[str] | None
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray]:
    """Resolve public body aliases, native IDs, and the retained collision geom order."""

    aliases = body_aliases(model)
    alias_to_native = {alias: index for index, alias in enumerate(aliases)}
    if body_names is None:
        selected_names = tuple(aliases)
        selected_ids = np.arange(model.nbody, dtype=np.intp)
    else:
        if isinstance(body_names, (str, bytes)) or not isinstance(body_names, Sequence):
            raise TypeError("ray body_names must be a sequence of strings or None")
        requested = tuple(body_names)
        if not requested:
            raise ValueError("ray body_names cannot be empty")
        if any(not isinstance(name, str) or not name for name in requested):
            raise TypeError("ray body_names must contain non-empty strings")
        if len(set(requested)) != len(requested):
            raise ValueError(f"ray body_names must be unique: {requested}")
        unknown = [name for name in requested if name not in alias_to_native]
        if unknown:
            raise KeyError(f"ray body_names are missing from the scene: {unknown}")
        selected_names = requested
        selected_ids = np.asarray([alias_to_native[name] for name in selected_names], dtype=np.intp)

    native_to_selected = np.full(model.nbody, -1, dtype=np.intp)
    native_to_selected[selected_ids] = np.arange(selected_ids.size, dtype=np.intp)
    geom_bodies = np.asarray(model.geom_bodyid, dtype=np.intp)
    collision_enabled = (np.asarray(model.geom_contype) != 0) | (
        np.asarray(model.geom_conaffinity) != 0
    )
    keep = (geom_bodies >= 0) & collision_enabled
    selected_keep = native_to_selected[geom_bodies[keep]] >= 0
    geom_ids = np.flatnonzero(keep)[selected_keep]
    return selected_names, selected_ids, native_to_selected, geom_ids


def ray_scene_from_mujoco_model(
    model: Any,
    *,
    body_names: Sequence[str] | None = None,
) -> RaySceneDescription:
    """Project collision-enabled primitive geometry and public body identity.

    A heightfield is not a primitive kind and fails closed here;
    :func:`ray_collision_from_mujoco_model` projects it as a mesh asset.
    """

    selected_names, _selected_ids, native_to_selected, geom_ids = _selected_mujoco_axes(
        model, body_names
    )
    table = geom_table(model, geom_ids)
    return RaySceneDescription(
        num_bodies=len(selected_names),
        geom_types=tuple(geom_type(int(native_type)) for native_type in table.native_types),
        geom_sizes=table.sizes,
        geom_local_pos=table.local_pos,
        geom_local_quat=table.local_quat,
        geom_body_ids=native_to_selected[table.body_ids],
        body_names=selected_names,
    )


def ray_collision_from_mujoco_model(
    model: Any,
    *,
    body_names: Sequence[str] | None = None,
    body_parent_ids: np.ndarray | None = None,
) -> RayCollisionDescription:
    """Project detached collision geometry, identity, tags, and mesh topology.

    A heightfield becomes the closed solid ``mj_ray`` intersects.
    """

    selected_names, selected_ids, native_to_selected, geom_ids = _selected_mujoco_axes(
        model, body_names
    )
    table = geom_table(model, geom_ids)
    meshes, geom_mesh_ids = mesh_assets(model, table, heightfields="solid")
    scene = RaySceneDescription(
        num_bodies=len(selected_names),
        geom_types=table.kinds,
        geom_sizes=table.sizes,
        geom_local_pos=table.local_pos,
        geom_local_quat=table.local_quat,
        geom_body_ids=native_to_selected[table.body_ids],
        body_names=selected_names,
    )

    # Ancestries are reported on the selected public body axis: a native
    # parent outside the selection makes the body a selected-axis root.
    native_parents = (
        np.asarray(body_parent_ids, dtype=np.intp)
        if body_parent_ids is not None
        else np.asarray(model.body_parentid, dtype=np.intp)
    )
    parents = np.full(selected_ids.size, -1, dtype=np.intp)
    for public_body_id, native_body_id in enumerate(selected_ids):
        if native_body_id == 0:
            continue
        native_parent = int(native_parents[native_body_id])
        if native_parent < 0 or native_parent == native_body_id:
            continue
        public_parent = int(native_to_selected[native_parent])
        if public_parent >= 0:
            parents[public_body_id] = public_parent

    return RayCollisionDescription(
        scene=scene,
        geom_names=tuple(geom_alias(model, geom_id) for geom_id in table.ids),
        geom_tags=geom_tags(model, table.ids),
        meshes=meshes,
        geom_mesh_ids=geom_mesh_ids,
        body_parent_ids=parents,
    )


__all__ = [
    "ray_collision_from_mujoco_model",
    "ray_scene_from_mujoco_model",
    "ray_site_frames_from_mujoco_model",
]
