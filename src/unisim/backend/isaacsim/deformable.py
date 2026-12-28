"""Serialize declared PhysX meshes for the shared worker protocol."""

from __future__ import annotations

from typing import Any

from unisim.scene.deformables import DeformableMesh


def deformable_mesh_payload(meshes: tuple[DeformableMesh, ...]) -> list[dict[str, Any]]:
    """Serialize mesh declarations for the mapped PhysX worker."""
    return [
        {
            "name": mesh.name,
            "vertices": mesh.vertices.tolist(),
            "elements": mesh.elements.tolist(),
            "youngs_modulus": mesh.youngs_modulus,
            "poisson_ratio": mesh.poisson_ratio,
            "density": mesh.density,
            "thickness": mesh.thickness,
            "flex_radius": mesh.flex_radius,
        }
        for mesh in meshes
    ]
