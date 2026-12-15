"""Detached descriptors shared by the ray-query and batch-render contracts.

Both contracts describe geometry as validated, write-protected
structure-of-arrays tables over the same public geometry kinds, mesh assets,
site frames, and pose tensor views. Those types and the table validation live
here once, under neutral names, so neither contract owns what both consume.
The module is NumPy-only: no engine SDK and no Torch is imported.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

_UNIT_QUAT_RTOL = 1e-5
_UNIT_QUAT_ATOL = 1e-6


class GeomType(str, Enum):
    """Geometry kinds shared by the perception contracts.

    Sizes follow the MuJoCo-style primitive conventions: sphere
    ``(radius, 0, 0)``; box half extents ``(x, y, z)``; cylinder and capsule
    ``(radius, half_length, 0)`` along the local ``+z`` axis; ellipsoid
    semi-axes ``(x, y, z)``. A plane is the infinite local ``z = 0`` plane
    with normal ``+z`` and ignores its sizes. A mesh references a
    :class:`MeshDescription` asset.
    """

    PLANE = "plane"
    SPHERE = "sphere"
    BOX = "box"
    CYLINDER = "cylinder"
    CAPSULE = "capsule"
    ELLIPSOID = "ellipsoid"
    MESH = "mesh"


# MuJoCo native geom type codes (``mjtGeom``) of the kinds above.
_MUJOCO_GEOM_TYPES: dict[int, GeomType] = {
    0: GeomType.PLANE,
    2: GeomType.SPHERE,
    3: GeomType.CAPSULE,
    4: GeomType.ELLIPSOID,
    5: GeomType.CYLINDER,
    6: GeomType.BOX,
    7: GeomType.MESH,
}
MUJOCO_HFIELD_TYPE = 1


def geom_type(native_type: int | str) -> GeomType:
    """Map a kind name or a MuJoCo native geom code to its :class:`GeomType`.

    A MuJoCo heightfield is not a primitive kind; callers project it to a
    mesh asset instead of mapping it here.
    """
    if isinstance(native_type, str):
        try:
            return GeomType(native_type)
        except ValueError:
            raise ValueError(f"no geometry kind is named {native_type!r}") from None
    if isinstance(native_type, bool) or not isinstance(native_type, (int, np.integer)):
        raise ValueError(f"a geom type is a kind name or a MuJoCo geom code, got {native_type!r}")
    if native_type == MUJOCO_HFIELD_TYPE:
        raise ValueError("MuJoCo hfield geoms are not a primitive kind; project them as meshes")
    try:
        return _MUJOCO_GEOM_TYPES[int(native_type)]
    except KeyError:
        raise ValueError(
            f"MuJoCo geom code {native_type!r} is not a public geometry kind"
        ) from None


@dataclass(frozen=True)
class MeshDescription:
    """One detached, deduplicated triangle-mesh asset in geom-local coordinates.

    ``asset_id`` identifies the mesh asset only. A geom instance is identified
    by its index and name in the descriptor that references the asset; multiple
    geom instances may reference one mesh asset. Identities are stable for the
    descriptor/materialization lifecycle, not across rebuilds or backends.
    Triangles must have positive area so face normals and ray hits are defined.
    """

    asset_id: str
    points: np.ndarray
    indices: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.asset_id, str) or not self.asset_id:
            raise TypeError("mesh asset_id must be a non-empty string")
        points = np.array(self.points, dtype=np.float32, copy=True)
        if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 3:
            raise ValueError("mesh points must be a finite array of shape (V, 3) with V >= 3")
        if not np.isfinite(points).all():
            raise ValueError("mesh points must be finite")
        indices = np.array(self.indices, dtype=np.int32, copy=True)
        if indices.ndim != 1 or indices.size < 3 or indices.size % 3 != 0:
            raise ValueError("mesh indices must be a flat triangle array of shape (3F,)")
        if indices.min() < 0 or indices.max() >= points.shape[0]:
            raise ValueError("mesh indices are outside [0, V)")
        triangles = points[indices.reshape(-1, 3)]
        edge1 = triangles[:, 1] - triangles[:, 0]
        edge2 = triangles[:, 2] - triangles[:, 0]
        areas = np.linalg.norm(np.cross(edge1, edge2), axis=1)
        if np.any(areas <= 0.0):
            raise ValueError("mesh triangles must have positive area")
        points.setflags(write=False)
        indices.setflags(write=False)
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "indices", indices)


@dataclass(frozen=True)
class SiteFrameDescription:
    """Detached named-site-to-body transform."""

    site_name: str
    body_name: str
    pos: np.ndarray
    quat: np.ndarray

    def __post_init__(self) -> None:
        for name, value in (("site_name", self.site_name), ("body_name", self.body_name)):
            if not isinstance(value, str) or not value:
                raise TypeError(f"SiteFrameDescription {name} must be non-empty")
        pos = np.asarray(self.pos, dtype=np.float64)
        quat = np.asarray(self.quat, dtype=np.float64)
        if pos.shape != (3,) or quat.shape != (4,):
            raise ValueError("SiteFrameDescription pos/quat must be vectors (3)/(4)")
        if not np.isfinite(pos).all() or not np.isfinite(quat).all():
            raise ValueError("SiteFrameDescription pos/quat must be finite")
        if not np.allclose(np.linalg.norm(quat), 1.0, rtol=_UNIT_QUAT_RTOL, atol=_UNIT_QUAT_ATOL):
            raise ValueError("SiteFrameDescription quat must be unit wxyz")
        pos = pos.copy()
        quat = quat.copy()
        pos.setflags(write=False)
        quat.setflags(write=False)
        object.__setattr__(self, "pos", pos)
        object.__setattr__(self, "quat", quat)


@dataclass(frozen=True)
class PoseTensorView:
    """Caller-owned Torch pose source bound by name and storage identity.

    ``pos_w`` and ``quat_w`` are the public full-batch views named by
    ``body_names`` with shapes ``(num_envs, num_bodies, 3)`` and
    ``(num_envs, num_bodies, 4)`` in ``wxyz`` order. The consumer aliases these
    tensors in place; it never copies, reorders quaternions, or extends their
    lifetime. They must remain float32 Torch tensors on the bound device with
    positive non-overlapping strides and innermost stride one (packed packet
    column blocks need not be globally contiguous) until the next tensor pose
    update or ``close``.
    """

    body_names: tuple[str, ...]
    pos_w: Any
    quat_w: Any

    def __post_init__(self) -> None:
        if (
            isinstance(self.body_names, (str, bytes))
            or not isinstance(self.body_names, Sequence)
            or not self.body_names
        ):
            raise TypeError("PoseTensorView body_names must be a non-empty sequence")
        names = tuple(self.body_names)
        if any(not isinstance(name, str) or not name for name in names):
            raise TypeError("PoseTensorView body names must be non-empty strings")
        if len(set(names)) != len(names):
            raise ValueError(f"PoseTensorView body_names must be unique: {names}")
        object.__setattr__(self, "body_names", names)

    def select(self, body_names: Sequence[str]) -> PoseTensorView:
        """Return the zero-copy view of one contiguous run of this view's body axis.

        ``body_names`` must equal a contiguous run of :attr:`body_names` in the
        same order, so the result stays a valid packed view of the same
        storage and two plugins that consume one pose plane never copy it.
        Any other selection fails closed instead of gathering rows: a caller
        that needs another order binds a body-pose source for it.
        """
        if isinstance(body_names, (str, bytes)):
            raise TypeError("PoseTensorView.select body_names must be a sequence of strings")
        names = tuple(body_names)
        if not names:
            raise ValueError("PoseTensorView.select requires at least one body")
        try:
            start = self.body_names.index(names[0])
        except ValueError:
            raise KeyError(f"PoseTensorView has no body {names[0]!r}") from None
        stop = start + len(names)
        if self.body_names[start:stop] != names:
            raise ValueError(
                f"PoseTensorView body order {self.body_names} does not hold {names} as one "
                "contiguous run; bind a body-pose source for that order instead of gathering"
            )
        return PoseTensorView(
            body_names=names, pos_w=self.pos_w[:, start:stop], quat_w=self.quat_w[:, start:stop]
        )


# --------------------------------------------------------------------------- #
# Structure-of-arrays table validation                                        #
# --------------------------------------------------------------------------- #


def float_table(
    subject: str, name: str, value: Any, shape: tuple[int, ...], dtype: Any = np.float64
) -> np.ndarray:
    """Return ``value`` as a detached, finite, write-protected array of ``shape``."""
    array = np.array(value, dtype=dtype, copy=True)
    if array.shape != shape:
        raise ValueError(f"{subject} {name} must have shape {shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{subject} {name} must be finite")
    array.setflags(write=False)
    return array


def unit_quat_table(subject: str, name: str, value: Any, shape: tuple[int, ...]) -> np.ndarray:
    """Return ``value`` as a float table whose last axis holds unit ``wxyz`` quaternions."""
    quats = float_table(subject, name, value, shape)
    norms = np.linalg.norm(quats, axis=-1)
    if not np.allclose(norms, 1.0, rtol=_UNIT_QUAT_RTOL, atol=_UNIT_QUAT_ATOL):
        raise ValueError(f"{subject} {name} requires unit wxyz quaternions")
    return quats


def index_table(
    subject: str, name: str, value: Any, count: int, bounds: str, low: int, high: int
) -> np.ndarray:
    """Return ``value`` as a write-protected ``intp`` vector inside the range ``bounds``.

    ``bounds`` names the half-open range ``[low, high)`` the way the descriptor
    documents it, such as ``[-1, num_bodies)``.
    """
    array = np.array(value, copy=True)
    if array.ndim != 1 or array.shape[0] != count or array.dtype.kind not in "iu":
        raise ValueError(f"{subject} {name} must be an integer array of shape ({count},)")
    if array.size and (array.min() < low or array.max() >= high):
        raise ValueError(f"{subject} {name} are outside {bounds}")
    array = array.astype(np.intp)
    array.setflags(write=False)
    return array


def geom_kinds(values: Any, subject: str) -> tuple[GeomType, ...]:
    """Return the geometry-kind column as :class:`GeomType` members.

    Each entry may be a member, its kind name, or a MuJoCo native geom code.
    """
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{subject} geom_types must be a sequence of geom type names")
    try:
        return tuple(geom_type(value) for value in values)
    except ValueError as error:
        raise ValueError(f"unknown {subject} geom type: {error}") from None


def unique_names(value: Any, subject: str, name: str) -> tuple[str, ...]:
    """Return a duplicate-free tuple of non-empty strings."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{subject} {name} must be a sequence of strings")
    names = tuple(value)
    if any(not isinstance(item, str) or not item for item in names):
        raise TypeError(f"{subject} {name} must contain non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError(f"{subject} {name} must be unique: {names}")
    return names


def select_body_names(
    aliases: Sequence[str], body_names: Sequence[str] | None, *, subject: str
) -> tuple[str, ...]:
    """Return the public body aliases a projection selects, in request order.

    ``aliases`` is the public body axis of one scene and ``None`` selects all
    of it. A selection must be a non-empty, duplicate-free sequence of known
    aliases; an unknown body fails closed instead of producing a partial axis.
    """
    if body_names is None:
        return tuple(aliases)
    if isinstance(body_names, (str, bytes)) or not isinstance(body_names, Sequence):
        raise TypeError(f"{subject} body_names must be a sequence of strings or None")
    requested = tuple(body_names)
    if not requested:
        raise ValueError(f"{subject} body_names cannot be empty")
    if any(not isinstance(name, str) or not name for name in requested):
        raise TypeError(f"{subject} body_names must contain non-empty strings")
    if len(set(requested)) != len(requested):
        raise ValueError(f"{subject} body_names must be unique: {requested}")
    known = set(aliases)
    missing = [name for name in requested if name not in known]
    if missing:
        raise KeyError(f"{subject} body_names are missing from the scene: {missing}")
    return requested


def geom_identities(value: Any, count: int, subject: str) -> tuple[str, ...]:
    """Return geom names, defaulting to the stable ``geom_<i>`` aliases."""
    if not value:
        return tuple(f"geom_{index}" for index in range(count))
    if len(value) != count:
        raise ValueError(
            f"{subject} geom_names must match num_geoms exactly; expected {count}, got {len(value)}"
        )
    names = tuple(value)
    if len(set(names)) != count:
        raise ValueError(f"{subject} geom_names must be unique: {names}")
    if any(not isinstance(name, str) or not name for name in names):
        raise TypeError(f"{subject} geom_names must contain non-empty strings")
    return names


def geom_tags(value: Any, count: int, subject: str) -> tuple[tuple[str, ...], ...]:
    """Return one sorted, duplicate-free tag tuple per geom."""
    if not value:
        return tuple(() for _ in range(count))
    if len(value) != count:
        raise ValueError(
            f"{subject} geom_tags must match num_geoms exactly; expected {count}, got {len(value)}"
        )
    normalized = []
    for tags in value:
        if isinstance(tags, (str, bytes)) or not isinstance(tags, Sequence):
            raise TypeError(f"{subject} geom_tags must be a sequence of tag sequences")
        values = tuple(tags)
        if any(not isinstance(tag, str) or not tag for tag in values):
            raise TypeError(f"{subject} geom tags must be non-empty strings")
        if len(set(values)) != len(values):
            raise ValueError(f"{subject} geom_tags must be unique: {values}")
        normalized.append(tuple(sorted(values)))
    return tuple(normalized)


def mesh_assets(value: Any, subject: str) -> tuple[MeshDescription, ...]:
    """Return the deduplicated mesh assets, each identified by a unique ``asset_id``."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{subject} meshes must be a sequence of MeshDescription values")
    meshes = tuple(value)
    if any(not isinstance(mesh, MeshDescription) for mesh in meshes):
        raise TypeError(f"{subject} meshes must contain MeshDescription values")
    asset_ids = tuple(mesh.asset_id for mesh in meshes)
    if len(set(asset_ids)) != len(asset_ids):
        raise ValueError(f"{subject} mesh asset identities must be unique: {asset_ids}")
    return meshes


def geom_mesh_table(
    value: Any, geom_types: Sequence[GeomType], num_meshes: int, subject: str
) -> np.ndarray:
    """Map each geom to its mesh asset index, ``-1`` for primitives.

    A mesh geom must reference an asset and a primitive must not.
    """
    count = len(geom_types)
    if value is None:
        mesh_ids = np.full(count, -1, dtype=np.intp)
    else:
        mesh_ids = index_table(
            subject, "geom_mesh_ids", value, count, "[-1, num_meshes)", -1, num_meshes
        )
    for geom_kind, mesh_index in zip(geom_types, mesh_ids.tolist(), strict=True):
        if (geom_kind == GeomType.MESH) != (mesh_index >= 0):
            raise ValueError(
                f"{subject} mesh geoms must reference a mesh and non-mesh geoms must use -1"
            )
    return mesh_ids


def body_ancestry(value: Any, num_bodies: int, subject: str) -> np.ndarray | None:
    """Return the optional per-body parent ids as a write-protected, acyclic table."""
    if value is None:
        return None
    parents = index_table(
        subject, "body_parent_ids", value, num_bodies, "[-1, num_bodies)", -1, num_bodies
    )
    for body in range(parents.size):
        visited: set[int] = set()
        cursor = body
        while cursor >= 0:
            if cursor in visited:
                raise ValueError(f"{subject} body_parent_ids must be acyclic")
            visited.add(cursor)
            cursor = int(parents[cursor])
    return parents


# --------------------------------------------------------------------------- #
# Heightfield assets                                                          #
# --------------------------------------------------------------------------- #


def heightfield_surface(
    x: np.ndarray, y: np.ndarray, surface_z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the top surface of one heightfield grid as ``(points, triangles)``.

    ``x`` holds the ascending column coordinates and ``y`` the ascending row
    coordinates; ``surface_z`` is the ``(len(y), len(x))`` elevation table in
    metres. Points are float32 ``(V, 3)`` in row-major grid order and the flat
    ``(3F,)`` triangle array splits every cell along the same diagonal, with
    both faces wound counter-clockwise seen from above.
    """
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    surface_z = np.asarray(surface_z, dtype=np.float32)
    nrow, ncol = surface_z.shape
    if x.shape != (ncol,) or y.shape != (nrow,):
        raise ValueError(
            f"heightfield grid axes {x.shape}/{y.shape} do not match the elevation table "
            f"{surface_z.shape}"
        )
    grid_x, grid_y = np.meshgrid(x, y)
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
    return points, triangles


def close_heightfield_solid(
    points: np.ndarray,
    triangles: np.ndarray,
    *,
    x: np.ndarray,
    y: np.ndarray,
    surface_z: np.ndarray,
    base_depth: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Close a heightfield top surface into the solid a ray intersects.

    The solid adds a skirt from every boundary edge down to ``z = 0`` and,
    when ``base_depth`` is positive, the base box ``z in [-base_depth, 0]``
    under the full footprint. The closed-solid strategy is adapted from
    MuJoCo-LiDAR's MIT-licensed heightfield mesh builder; see NOTICE for
    attribution. ``points`` and ``triangles`` are the result of
    :func:`heightfield_surface` for the same ``x``, ``y``, and ``surface_z``.
    """
    half_x, half_y = -float(x[0]), -float(y[0])
    additional_points: list[tuple[float, float, float]] = []
    additional_triangles: list[tuple[int, int, int]] = []

    def add_vertex(x_value: float, y_value: float, z_value: float) -> int:
        additional_points.append((x_value, y_value, z_value))
        return len(points) + len(additional_points) - 1

    boundary_edges: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for column_index in range(len(x) - 1):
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
    for row_index in range(len(y) - 1):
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
        triangles = np.concatenate((triangles, np.asarray(additional_triangles, dtype=np.int64)))
    return points, triangles


__all__ = [
    "GeomType",
    "MeshDescription",
    "PoseTensorView",
    "SiteFrameDescription",
    "close_heightfield_solid",
    "geom_type",
    "heightfield_surface",
    "select_body_names",
]
