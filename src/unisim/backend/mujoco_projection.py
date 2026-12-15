"""Shared cold-path readers for the MuJoCo-family perception projections.

The ray-collision and render projections differ only in what they select and
in the body each geom attaches to. Everything else -- body aliases, geom
kinds, the native geom tables, geom names and tags, mesh and heightfield
assets, and named-model lookups -- is read here once. The body-pose plane
resolves its body axis through the same aliases and the same body tree. A
model is duck-typed through its public arrays. Mesh assets go through the
shared ``geom_mesh`` extraction, which loads the optional MuJoCo package on
this cold path; nothing here imports an engine SDK at module import.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, NoReturn

import numpy as np

from ..perception.descriptors import (
    MUJOCO_HFIELD_TYPE,
    GeomType,
    MeshDescription,
    close_heightfield_solid,
    geom_type,
    heightfield_surface,
    select_body_names,
)
from ..utils.math import np_quat_apply, np_quat_mul
from ..visualization.mujoco_geom import geom_mesh
from .body_pose import BodyPoseRows, StaticBodyPose, identity_pose


@dataclass(frozen=True)
class ModelObjectName:
    """The name accessor of one native model object, as the projections look names up.

    A model presented through a reader, such as a compiled Motrix or Warp
    model, returns one of these from ``body``, ``geom``, ``mesh``, and
    ``hfield``; an empty name makes the projection assign its stable alias.
    """

    name: str


#: Triangle form of a heightfield: the ``surface`` an image shows, or the
#: ``solid`` a ray intersects, closed with a skirt and its base.
HeightfieldShape = Literal["surface", "solid"]

_IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def body_aliases(model: Any) -> list[str]:
    """Return one public alias per native body: its name, or ``body_<i>`` if unnamed."""
    aliases: list[str] = []
    occupied: set[str] = set()
    for index in range(int(model.nbody)):
        alias = model.body(index).name or f"body_{index}"
        if alias in occupied:
            raise ValueError(f"MuJoCo body identity {alias!r} is not unique")
        aliases.append(alias)
        occupied.add(alias)
    return aliases


def requested_body_names(
    model: Any, body_names: Sequence[str] | None, *, subject: str
) -> tuple[str, ...]:
    """Return the public body aliases one projection selects, in request order.

    ``None`` selects every body in model order. A selection must be a
    non-empty, duplicate-free sequence of known public aliases.
    """
    return select_body_names(body_aliases(model), body_names, subject=subject)


def body_pose_rows(
    model: Any,
    body_names: Sequence[str] | None,
    *,
    tracked_names: Sequence[str],
    variants: bool,
) -> BodyPoseRows:
    """Resolve a public body axis into rows physics poses and rows that never move.

    A tracked body is a runtime row. The world body, and any body with no
    jointed or mocap body at or above it, keeps its authored world pose and is
    a constant row: physics cannot move it, so no runtime publication is
    spent on it. Under fixed variants such a body may sit at a different
    offset per environment, so an untracked static body fails closed there.
    A body that physics poses but the backend does not track fails closed with
    the fix, because a pose plane must never publish a stale pose.
    """
    requested = requested_body_names(model, body_names, subject="body pose")
    tracked = set(tracked_names)
    native_of = {alias: index for index, alias in enumerate(body_aliases(model))}
    tree = BodyTree(model)
    static: list[StaticBodyPose] = []
    for name in requested:
        if name in tracked:
            continue
        native = native_of[name]
        if native == 0:
            static.append(identity_pose(name))
        elif tree.nearest_mover(native) >= 0:
            raise NotImplementedError(
                f"body pose axis requests {name!r}, which physics poses but this backend does "
                "not track; construct the backend with body_state_required=True and include "
                "every posed body in tracked_body_names, or give an unnamed body a name"
            )
        elif variants:
            raise NotImplementedError(
                f"body pose axis requests static body {name!r}, which this backend does not "
                "track; under fixed variants its offset can differ per environment, so include "
                "it in tracked_body_names"
            )
        else:
            pos, quat = tree.transform(native, 0)
            static.append(StaticBodyPose(body_name=name, pos=pos, quat=quat))
    return BodyPoseRows(body_names=requested, static_poses=tuple(static))


def named_index(model: Any, kind: str, name: str) -> int:
    """Return the index of the named ``kind`` of model object, such as a site or camera.

    MuJoCo raises ``KeyError`` for an unknown name; every projection reports the
    same ``ValueError`` instead.
    """
    if name:
        try:
            index = int(getattr(model, kind)(name).id)
        except KeyError:
            index = -1
        if index >= 0:
            return index
    raise ValueError(f"{kind.capitalize()} '{name}' not found in MuJoCo model")


def geom_alias(model: Any, geom_id: int | np.integer) -> str:
    """Return the public alias of one geom: its name, or ``geom_<i>`` if unnamed."""
    return model.geom(int(geom_id)).name or f"geom_{int(geom_id)}"


def _require_asset(model: Any, geom_id: int, native_type: int) -> NoReturn:
    """Fail closed when a mesh or heightfield geom references no asset."""
    kind = "hfield" if native_type == MUJOCO_HFIELD_TYPE else "mesh"
    raise NotImplementedError(
        f"projection found a {kind} geom {geom_alias(model, geom_id)!r} without an asset"
    )


def geom_tags(model: Any, geom_ids: Sequence[int] | np.ndarray) -> tuple[tuple[str, ...], ...]:
    """Return the source-qualified group tag of each selected geom.

    A model may spell its own tag through ``geom_tag(index)``; otherwise the
    tag is the MuJoCo geom group.
    """
    ids = np.asarray(geom_ids, dtype=np.intp)
    tag_of = getattr(model, "geom_tag", None)
    if tag_of is not None:
        return tuple((str(tag_of(int(geom_id))),) for geom_id in ids)
    groups = np.asarray(model.geom_group, dtype=np.intp)
    return tuple((f"mujoco:geom_group:{int(groups[int(geom_id)])}",) for geom_id in ids)


@dataclass(frozen=True)
class GeomTable:
    """The native geoms one projection selected, read from a model.

    ``native_types`` keeps the MuJoCo codes; ``kinds`` is the public kind of
    each geom after projection, where a mesh and a heightfield are both
    :attr:`GeomType.MESH` assets. ``data_ids`` names the mesh or heightfield
    asset of such a geom and is ``-1`` for a primitive.
    """

    ids: np.ndarray
    native_types: np.ndarray
    kinds: tuple[GeomType, ...]
    sizes: np.ndarray
    local_pos: np.ndarray
    local_quat: np.ndarray
    body_ids: np.ndarray
    data_ids: np.ndarray

    def __len__(self) -> int:
        return int(self.ids.size)


def _projected_kind(native_type: int) -> GeomType:
    """Map one MuJoCo geom code to its public kind; a heightfield becomes a mesh asset."""
    if native_type == MUJOCO_HFIELD_TYPE:
        return GeomType.MESH
    try:
        return geom_type(native_type)
    except ValueError:
        raise NotImplementedError(
            f"projection does not support MuJoCo geom type {native_type}"
        ) from None


def geom_table(model: Any, geom_ids: Sequence[int] | np.ndarray) -> GeomTable:
    """Read the type, size, body-local pose, owning body, and asset of each selected geom."""
    ids = np.asarray(geom_ids, dtype=np.intp)
    native_types = np.asarray(model.geom_type, dtype=np.int64)[ids]
    return GeomTable(
        kinds=tuple(_projected_kind(int(native_type)) for native_type in native_types),
        ids=ids,
        native_types=native_types,
        sizes=np.asarray(model.geom_size, dtype=np.float64)[ids],
        local_pos=np.asarray(model.geom_pos, dtype=np.float64)[ids],
        local_quat=np.asarray(model.geom_quat, dtype=np.float64)[ids],
        body_ids=np.asarray(model.geom_bodyid, dtype=np.intp)[ids],
        data_ids=np.asarray(model.geom_dataid, dtype=np.intp)[ids],
    )


def mesh_asset_id(model: Any, kind: str, data_id: int) -> str:
    """Return the stable public identity of one mesh or heightfield asset.

    The identity is qualified by the model's ``asset_source``, which is
    ``mujoco`` unless the model names its own engine.
    """
    name = model.mesh(data_id).name if kind == "mesh" else model.hfield(data_id).name
    source = getattr(model, "asset_source", "mujoco")
    return f"{source}:{kind}:{name if name else data_id}"


def positive_area_faces(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Drop the triangles with zero area; they have no surface to hit, shade, or trace."""
    corners = points[triangles]
    areas = np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    return triangles[areas > 0.0]


def hfield_triangles(
    model: Any, hfield_id: int, *, solid: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate one heightfield into ``(points, triangles)`` in its geom frame.

    The surface is the top grid with faces wound upward. ``solid`` closes it
    into the solid ``mj_ray`` intersects: a skirt down to the base plane along
    the boundary and, for a heightfield with a base depth, the base box.
    """
    nrow = int(model.hfield_nrow[hfield_id])
    ncol = int(model.hfield_ncol[hfield_id])
    address = int(model.hfield_adr[hfield_id])
    heights = np.asarray(
        model.hfield_data[address : address + nrow * ncol], dtype=np.float64
    ).reshape(nrow, ncol)
    half_x, half_y, elevation_scale, base_depth = np.asarray(
        model.hfield_size[hfield_id], dtype=np.float64
    )
    x = np.linspace(-half_x, half_x, ncol, dtype=np.float32)
    y = np.linspace(-half_y, half_y, nrow, dtype=np.float32)
    surface_z = (heights * elevation_scale).astype(np.float32)
    points, triangles = heightfield_surface(x, y, surface_z)
    if not solid:
        return points, triangles
    return close_heightfield_solid(
        points, triangles, x=x, y=y, surface_z=surface_z, base_depth=base_depth
    )


def mesh_assets(
    model: Any, table: GeomTable, *, heightfields: HeightfieldShape
) -> tuple[tuple[MeshDescription, ...], np.ndarray]:
    """Read one deduplicated triangle asset per heightfield or mesh a table references.

    ``heightfields`` selects the heightfield form. Returns the assets and, per
    table geom, the index of its asset or ``-1`` for a primitive.
    """
    meshes: list[MeshDescription] = []
    asset_indices: dict[str, int] = {}
    geom_mesh_ids = np.full(len(table), -1, dtype=np.intp)
    for index, (kind, native_type, data_id) in enumerate(
        zip(table.kinds, table.native_types.tolist(), table.data_ids.tolist(), strict=True)
    ):
        if kind != GeomType.MESH:
            continue
        geom_id = int(table.ids[index])
        is_heightfield = native_type == MUJOCO_HFIELD_TYPE
        asset_kind = "hfield" if is_heightfield else "mesh"
        if data_id < 0:
            _require_asset(model, geom_id, native_type)
        asset_id = mesh_asset_id(model, asset_kind, data_id)
        if asset_id not in asset_indices:
            if is_heightfield:
                points, triangles = hfield_triangles(model, data_id, solid=heightfields == "solid")
            else:
                extracted = geom_mesh(model, geom_id)
                if extracted is None:
                    _require_asset(model, geom_id, native_type)
                points = np.array(extracted[0], dtype=np.float32, copy=True)
                triangles = np.array(extracted[1], dtype=np.int32, copy=True).reshape(-1, 3)
            triangles = positive_area_faces(points, triangles)
            asset_indices[asset_id] = len(meshes)
            meshes.append(
                MeshDescription(asset_id=asset_id, points=points, indices=triangles.reshape(-1))
            )
        geom_mesh_ids[index] = asset_indices[asset_id]
    return tuple(meshes), geom_mesh_ids


class BodyTree:
    """Read-only parent-relative body offsets of one MuJoCo-family model.

    A mover is a jointed or mocap body: the only kind physics can pose. The
    render projection folds every body welded to a mover into it.
    """

    def __init__(self, model: Any) -> None:
        self.mover = (np.asarray(model.body_jntnum) > 0) | (np.asarray(model.body_mocapid) >= 0)
        self.parent = np.asarray(model.body_parentid, dtype=np.intp)
        self.pos = np.asarray(model.body_pos, dtype=np.float64)
        self.quat = np.asarray(model.body_quat, dtype=np.float64)

    def nearest_mover(self, body: int) -> int:
        """Return the closest jointed or mocap body at or above ``body``, or ``-1``."""
        cursor = int(body)
        while cursor > 0 and not self.mover[cursor]:
            cursor = int(self.parent[cursor])
        return cursor if self.mover[cursor] else -1

    def parent_mover(self, body: int) -> int:
        """Return the nearest jointed or mocap ancestor of the mover ``body``, or ``-1``."""
        return self.nearest_mover(int(self.parent[body]))

    def transform(self, body: int, ancestor: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the pose of ``body`` relative to ``ancestor`` along fixed body offsets."""
        pos = np.zeros(3, dtype=np.float64)
        quat = _IDENTITY_QUAT.copy()
        cursor = int(body)
        while cursor != int(ancestor):
            pos = self.pos[cursor] + np_quat_apply(self.quat[cursor], pos)
            quat = np_quat_mul(self.quat[cursor], quat)
            cursor = int(self.parent[cursor])
        return pos, quat


__all__ = [
    "BodyTree",
    "GeomTable",
    "HeightfieldShape",
    "ModelObjectName",
    "body_aliases",
    "body_pose_rows",
    "geom_alias",
    "geom_table",
    "geom_tags",
    "hfield_triangles",
    "mesh_asset_id",
    "mesh_assets",
    "named_index",
    "positive_area_faces",
    "requested_body_names",
]
