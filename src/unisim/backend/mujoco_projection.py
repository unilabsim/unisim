"""Shared cold-path readers for the MuJoCo-family perception projections.

The ray-collision and render projections differ only in what they select and
in the body each geom attaches to. Everything else -- body aliases, geom
kinds, the native geom tables, geom names and tags, mesh and heightfield
assets, and named-model lookups -- is read here once. A model is duck-typed
through its public arrays. Mesh assets go through the shared ``geom_mesh``
extraction, which loads the optional MuJoCo package on this cold path; nothing
here imports an engine SDK at module import.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, NoReturn

import numpy as np

from ..perception.descriptors import MUJOCO_HFIELD_TYPE, GeomType, MeshDescription, geom_type
from ..utils.math import np_quat_apply, np_quat_mul
from ..visualization.mujoco_geom import geom_mesh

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
    """Return the opaque geom-group tag of each selected geom."""
    groups = np.asarray(model.geom_group, dtype=np.intp)
    return tuple(
        (f"mujoco:geom_group:{int(groups[int(geom_id)])}",) for geom_id in np.asarray(geom_ids)
    )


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
    """Return the stable public identity of one mesh or heightfield asset."""
    name = model.mesh(data_id).name if kind == "mesh" else model.hfield(data_id).name
    return f"mujoco:{kind}:{name if name else data_id}"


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
    the boundary and, for a heightfield with a base depth, the base box. The
    closed-solid strategy is adapted from MuJoCo-LiDAR's MIT-licensed heightfield
    mesh builder; see NOTICE for attribution.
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
    grid_x, grid_y = np.meshgrid(x, y)
    surface_z = (heights * elevation_scale).astype(np.float32)
    points = np.stack((grid_x, grid_y, surface_z), axis=-1).reshape(-1, 3)

    cells = np.arange((nrow - 1) * (ncol - 1), dtype=np.int64).reshape(nrow - 1, ncol - 1)
    row = cells // (ncol - 1)
    column = cells % (ncol - 1)
    lower_left = row * ncol + column
    lower_right = lower_left + 1
    upper_left = lower_left + ncol
    upper_right = upper_left + 1
    # Both faces wind counter-clockwise seen from above, so their normal is +z.
    triangles = np.stack(
        (
            np.stack((lower_left, lower_right, upper_right), axis=-1),
            np.stack((lower_left, upper_right, upper_left), axis=-1),
        ),
        axis=2,
    ).reshape(-1, 3)

    if not solid:
        return points, triangles

    additional_points: list[tuple[float, float, float]] = []
    additional_triangles: list[tuple[int, int, int]] = []

    def add_vertex(x_value: float, y_value: float, z_value: float) -> int:
        additional_points.append((x_value, y_value, z_value))
        return len(points) + len(additional_points) - 1

    boundary_edges: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for column_index in range(ncol - 1):
        boundary_edges.extend(
            (
                (
                    (float(x[column_index]), -half_y, float(surface_z[0, column_index])),
                    (float(x[column_index + 1]), -half_y, float(surface_z[0, column_index + 1])),
                ),
                (
                    (float(x[column_index]), half_y, float(surface_z[-1, column_index])),
                    (float(x[column_index + 1]), half_y, float(surface_z[-1, column_index + 1])),
                ),
            )
        )
    for row_index in range(nrow - 1):
        boundary_edges.extend(
            (
                (
                    (-half_x, float(y[row_index]), float(surface_z[row_index, 0])),
                    (-half_x, float(y[row_index + 1]), float(surface_z[row_index + 1, 0])),
                ),
                (
                    (half_x, float(y[row_index]), float(surface_z[row_index, -1])),
                    (half_x, float(y[row_index + 1]), float(surface_z[row_index + 1, -1])),
                ),
            )
        )
    for first, second in boundary_edges:
        if first[2] == 0.0 and second[2] == 0.0:
            continue
        first_top = add_vertex(*first)
        second_top = add_vertex(*second)
        first_base = add_vertex(first[0], first[1], 0.0)
        second_base = add_vertex(second[0], second[1], 0.0)
        additional_triangles.extend(
            ((first_base, second_base, second_top), (first_base, second_top, first_top))
        )

    if base_depth > 0.0:
        corners = ((-half_x, -half_y), (half_x, -half_y), (half_x, half_y), (-half_x, half_y))
        top_ring = [add_vertex(x_value, y_value, 0.0) for x_value, y_value in corners]
        bottom_ring = [add_vertex(x_value, y_value, -base_depth) for x_value, y_value in corners]
        top0, top1, top2, top3 = top_ring
        bottom0, bottom1, bottom2, bottom3 = bottom_ring
        additional_triangles.extend(
            (
                (top0, top1, top2),
                (top0, top2, top3),
                (bottom0, bottom2, bottom1),
                (bottom0, bottom3, bottom2),
                (bottom0, bottom1, top1),
                (bottom0, top1, top0),
                (bottom1, bottom2, top2),
                (bottom1, top2, top1),
                (bottom2, bottom3, top3),
                (bottom2, top3, top2),
                (bottom3, bottom0, top0),
                (bottom3, top0, top3),
            )
        )

    if additional_points:
        points = np.concatenate((points, np.asarray(additional_points, dtype=np.float32)))
        triangles = np.concatenate(
            (triangles, np.asarray(additional_triangles, dtype=np.int64))
        )
    return points, triangles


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
                points, triangles = hfield_triangles(
                    model, data_id, solid=heightfields == "solid"
                )
            else:
                extracted = geom_mesh(model, geom_id)
                if extracted is None:
                    _require_asset(model, geom_id, native_type)
                points = np.array(extracted[0], dtype=np.float32, copy=True)
                triangles = np.array(extracted[1], dtype=np.int32, copy=True).reshape(-1, 3)
            triangles = positive_area_faces(points, triangles)
            asset_indices[asset_id] = len(meshes)
            meshes.append(
                MeshDescription(
                    asset_id=asset_id, points=points, indices=triangles.reshape(-1)
                )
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
    "body_aliases",
    "geom_alias",
    "geom_table",
    "geom_tags",
    "hfield_triangles",
    "mesh_asset_id",
    "mesh_assets",
    "named_index",
    "positive_area_faces",
]
