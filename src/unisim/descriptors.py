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
            raise ValueError(f"PoseTensorView body names must be unique: {names}")
        object.__setattr__(self, "body_names", names)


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


def unit_quat_table(
    subject: str, name: str, value: Any, shape: tuple[int, ...]
) -> np.ndarray:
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


def geom_identities(value: Any, count: int, subject: str) -> tuple[str, ...]:
    """Return geom names, defaulting to the stable ``geom_<i>`` aliases."""
    if not value:
        return tuple(f"geom_{index}" for index in range(count))
    if len(value) != count:
        raise ValueError(
            f"{subject} geom_names must match num_geoms exactly; "
            f"expected {count}, got {len(value)}"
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
            f"{subject} geom_tags must match num_geoms exactly; "
            f"expected {count}, got {len(value)}"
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


__all__ = [
    "GeomType",
    "MeshDescription",
    "PoseTensorView",
    "SiteFrameDescription",
    "geom_type",
]
