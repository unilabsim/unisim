"""Portable finite-element mesh declarations for deformable simulations."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np

from unisim.scene.entities import _entity_name


def _positive(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def _freeze(array: np.ndarray) -> np.ndarray:
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True, eq=False)
class DeformableMesh:
    """Named rest mesh with SI material parameters and fixed vertex ordering.

    Vertices are local environment coordinates in metres. Elements are oriented
    triangles (shell) or positively oriented tetrahedra (volume). Density is in
    kg/m³, Young's modulus in Pa, and full shell thickness in metres.
    """

    name: str
    vertices: np.ndarray
    elements: np.ndarray
    youngs_modulus: float = 1e4
    poisson_ratio: float = 0.3
    density: float = 1000.0
    thickness: float | None = None
    # Optional collision radius in metres for adapters with a contact offset.
    flex_radius: float | None = None

    def __post_init__(self) -> None:
        _entity_name(self.name)
        if self.flex_radius is not None:
            object.__setattr__(self, "flex_radius", _positive(self.flex_radius, "flex_radius"))
        vertices = np.asarray(self.vertices)
        elements = np.asarray(self.elements)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.dtype.kind not in "fi":
            raise ValueError("vertices must have shape (V, 3) and contain real numbers")
        if not np.isfinite(vertices).all():
            raise ValueError("vertices must be finite")
        if (
            elements.ndim != 2
            or elements.shape[1] not in (3, 4)
            or elements.shape[0] == 0
            or elements.dtype.kind not in "iu"
        ):
            raise ValueError("elements must contain triangle or tetrahedron integer indices")
        if elements.min() < 0 or elements.max() >= len(vertices):
            raise ValueError("elements contain an out-of-range vertex")
        if len(np.unique(elements)) != len(vertices):
            raise ValueError("every vertex must belong to an element")
        ordered = np.sort(elements, axis=1)
        if np.any(np.diff(ordered, axis=1) == 0) or len(np.unique(ordered, axis=0)) != len(
            elements
        ):
            raise ValueError("elements must be unique and reference distinct vertices")
        vertices = np.asarray(vertices, dtype=np.float32)
        if not np.isfinite(vertices).all():
            raise ValueError("vertices exceed float32 range")
        edges = (
            vertices.astype(np.float64)[elements[:, 1:]]
            - vertices.astype(np.float64)[elements[:, :1]]
        )
        if elements.shape[1] == 4:
            if self.thickness is not None:
                raise ValueError("thickness applies only to triangle shells")
            if np.any(np.linalg.det(edges) <= 0):
                raise ValueError("tetrahedra must have positive signed volume")
        else:
            if self.thickness is None:
                raise ValueError("triangle shells require thickness")
            object.__setattr__(self, "thickness", _positive(self.thickness, "thickness"))
            if np.any(np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1) == 0):
                raise ValueError("triangles must have positive area")
        object.__setattr__(self, "youngs_modulus", _positive(self.youngs_modulus, "youngs_modulus"))
        object.__setattr__(self, "density", _positive(self.density, "density"))
        if (
            isinstance(self.poisson_ratio, (bool, np.bool_))
            or not isinstance(self.poisson_ratio, Real)
            or not 0 <= self.poisson_ratio < 0.5
        ):
            raise ValueError("poisson_ratio must be in [0, 0.5)")
        object.__setattr__(self, "poisson_ratio", float(self.poisson_ratio))
        object.__setattr__(self, "vertices", _freeze(vertices))
        object.__setattr__(self, "elements", _freeze(elements.astype(np.int32)))

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        # Reload persisted declarations through validation and immutable storage.
        return type(self), (
            self.name,
            self.vertices,
            self.elements,
            self.youngs_modulus,
            self.poisson_ratio,
            self.density,
            self.thickness,
            self.flex_radius,
        )

    @property
    def is_volume(self) -> bool:
        return bool(self.elements.shape[1] == 4)

    @property
    def lame_parameters(self) -> tuple[float, float]:
        """Three-dimensional shear and first Lamé moduli in pascals."""
        young, poisson = self.youngs_modulus, self.poisson_ratio
        return (
            young / (2 * (1 + poisson)),
            young * poisson / ((1 + poisson) * (1 - 2 * poisson)),
        )


def common_flex_radius(meshes: Iterable[DeformableMesh], backend: str) -> float | None:
    """Resolve the collision offset for a solver with one global setting."""
    radii = {mesh.flex_radius for mesh in meshes}
    if len(radii) > 1:
        raise NotImplementedError(f"{backend} requires one common flex_radius for all meshes")
    return next(iter(radii), None)


def validate_deformable_meshes(meshes: tuple[DeformableMesh, ...]) -> None:
    """Validate declared mesh names and types."""
    if not isinstance(meshes, tuple) or any(
        not isinstance(mesh, DeformableMesh) for mesh in meshes
    ):
        raise TypeError("meshes must be a tuple of DeformableMesh")
    if len({mesh.name for mesh in meshes}) != len(meshes):
        raise ValueError("deformable mesh names must be unique")
