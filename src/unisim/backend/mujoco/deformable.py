"""Inject declared FEM meshes into a MuJoCo ``MjSpec`` as flex objects.

MuJoCo 4.2 removed ``<flex>`` from the XML schema; flex is authored only through
``MjSpec.add_flex``. A flex vertex is a body with a free joint, so this module
creates one body per declared vertex (mass from the declared density and the
vertex's share of the element volume), binds the vertices to a flex with
``elastic3d`` Neo-Hookean volume elasticity or ``elastic2d`` shell elasticity,
and forces the discrete integrator that Neo-Hookean flex requires.

The published nodal state is the flex vertex position and velocity that MuJoCo
derives from the body poses; selected commits write the body ``qpos``/``qvel``,
and nodal forces are ``xfrc_applied`` on the vertex bodies.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from unisim.scene.deformables import DeformableMesh


class FlexInjectionError(ValueError):
    """A declared mesh cannot be represented as a MuJoCo flex."""


def _vertex_masses(mesh: DeformableMesh) -> np.ndarray:
    """Lump the declared density over the element volumes onto the vertices."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    elements = np.asarray(mesh.elements)
    if elements.shape[1] == 4:
        corners = vertices[elements]
        volumes = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6.0)
    else:
        assert mesh.thickness is not None
        corners = vertices[elements]
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        areas = np.linalg.norm(cross, axis=-1) / 2.0
        volumes = areas * float(mesh.thickness)
    masses = np.zeros(len(vertices), dtype=np.float64)
    for element, volume in zip(elements, volumes, strict=True):
        masses[element] += volume / elements.shape[1]
    masses *= float(mesh.density)
    if not np.isfinite(masses).all() or (masses <= 0).any():
        raise FlexInjectionError(
            f"flex mesh {mesh.name!r} has a vertex with non-positive mass; "
            "check element orientation and density"
        )
    return masses


def _vertex_inertia(mesh: DeformableMesh, mass: np.ndarray) -> np.ndarray:
    """Diagonal inertia of a sphere whose radius is the mean vertex spacing."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    elements = np.asarray(mesh.elements)
    edges = np.vstack((elements[:, [0, 1]], elements[:, [1, 2]]))
    if elements.shape[1] == 4:
        edges = np.vstack((edges, elements[:, [0, 2]], elements[:, [0, 3]]))
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    radius = float(np.mean(lengths)) / 2.0
    return 0.4 * mass * radius * radius


def inject_deformables(spec: Any, meshes: tuple[DeformableMesh, ...]) -> dict[str, list[str]]:
    """Add one flex per declared mesh and return ``{mesh: [vertex body names]}``.

    Empty ``meshes`` leaves ``spec`` untouched, so rigid-only scenes keep their
    integrator. The returned body names index the vertex order of each mesh.
    """
    if not meshes:
        return {}
    import mujoco

    # Neo-Hookean flex elasticity is only stable under the discrete integrator.
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
    vertex_bodies: dict[str, list[str]] = {}
    for mesh in meshes:
        masses = _vertex_masses(mesh)
        inertias = _vertex_inertia(mesh, masses)
        names: list[str] = []
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        for index, (position, mass, inertia) in enumerate(
            zip(vertices, masses, inertias, strict=True)
        ):
            body = spec.worldbody.add_body(
                name=f"{mesh.name}__v{index}",
                pos=position.tolist(),
                mass=float(mass),
                inertia=[float(inertia)] * 3,
                explicitinertial=True,
            )
            body.add_joint(
                name=f"{mesh.name}__v{index}", type=mujoco.mjtJoint.mjJNT_FREE
            )
            names.append(body.name)
        elements = np.asarray(mesh.elements)
        dimension = 3 if elements.shape[1] == 4 else 2
        flex = spec.add_flex(
            name=mesh.name,
            dim=dimension,
            elem=[int(index) for index in elements.reshape(-1)],
            vertbody=names,
            radius=0.002,
        )
        if dimension == 3:
            flex.elastic3d = 1
            flex.young = float(mesh.youngs_modulus)
            flex.poisson = float(mesh.poisson_ratio)
        else:
            assert mesh.thickness is not None
            flex.elastic2d = 1
            flex.young = float(mesh.youngs_modulus)
            flex.poisson = float(mesh.poisson_ratio)
            flex.thickness = float(mesh.thickness)
        vertex_bodies[mesh.name] = names
    return vertex_bodies
