"""Declared-topology FEM entities for the Genesis adapter.

Genesis 1.3.3 builds every ``FEMEntity`` from a morph: ``sample()`` welds the
morph surface, tetrahedralizes it with TetGen and splits surface tets, so the
simulated vertices and elements never match a caller-declared mesh. The
UniSim deformable contract promises the declared vertex order, so this module
registers FEM entities whose ``sample()`` only calls ``instantiate`` with the
declared arrays. Everything after ``sample()`` in ``FEMEntity.__init__`` —
surface-triangle extraction, target variables and checkpoints — runs unchanged.

The entity has no visual geoms, so it renders nothing; RL consumers read nodal
state through ``get_deformable_views``. The module fails closed when the
installed Genesis does not expose the 1.3.3 entity shape it patches.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from unisim.scene.deformables import DeformableMesh


class DeclaredTopologyUnsupportedError(RuntimeError):
    """The installed Genesis FEM entity does not expose the patched surface."""


def _require_genesis_fem_shape(gs: Any) -> None:
    from genesis.engine.entities.fem_entity import FEMEntity

    required = ("sample", "instantiate", "get_frame", "set_pos", "set_vel")
    missing = [name for name in required if not callable(getattr(FEMEntity, name, None))]
    if missing:
        raise DeclaredTopologyUnsupportedError(
            "Genesis FEMEntity lacks the 1.3.3 declared-topology surface: "
            f"missing {missing}; the adapter supports genesis-world==1.3.3"
        )


def make_fem_entity_class(gs: Any, vertices: np.ndarray, elements: np.ndarray) -> type:
    """Return an ``FEMEntity`` subclass whose ``sample()`` keeps the declared mesh."""
    import trimesh
    from genesis.engine.entities.fem_entity import FEMEntity, FEMVisGeom

    verts = np.ascontiguousarray(vertices, dtype=np.float32)
    elems = np.ascontiguousarray(elements, dtype=np.int32)
    # The render mesh is the declared boundary: the triangles themselves for a
    # shell, or the boundary facets of the tetrahedra for a volume. Render
    # vertices coincide with simulated vertices, so ``sim_verts_idx`` is the
    # identity and the rasterizer skin follows the solver state one-to-one.
    surface_faces = _boundary_triangles(elems)

    class DeclaredFEMEntity(FEMEntity):
        """FEM entity simulated on the exact declared vertices and elements."""

        def sample(self) -> None:
            self.instantiate(verts, elems)
            vmesh = gs.Mesh.from_trimesh(
                trimesh.Trimesh(vertices=verts, faces=surface_faces, process=False),
                surface=self.surface,
            )
            self._vgeoms = [
                FEMVisGeom(
                    entity=self,
                    vvert_start=self._vvert_start,
                    vface_start=self._vface_start,
                    vmesh=vmesh,
                    sim_verts_idx=np.arange(len(verts)),
                )
            ]

    DeclaredFEMEntity.__name__ = "DeclaredFEMEntity"
    DeclaredFEMEntity.__qualname__ = DeclaredFEMEntity.__name__
    return DeclaredFEMEntity


def _boundary_triangles(elements: np.ndarray) -> np.ndarray:
    """Boundary facets of a tetrahedral mesh, or the triangles of a shell."""
    if elements.shape[1] == 3:
        return elements
    faces: list[tuple[int, int, int]] = []
    for tet in elements:
        a, b, c, d = (int(v) for v in tet)
        faces.extend(((a, c, b), (b, c, d), (a, b, d), (a, d, c)))
    faces_array = np.asarray(faces, dtype=np.int32)
    _, counts = np.unique(np.sort(faces_array, axis=1), axis=0, return_counts=True)
    return faces_array[counts == 1]


def fem_material(gs: Any, mesh: DeformableMesh) -> Any:
    """Map one portable mesh onto a native FEM material with the declared SI values."""
    elements = np.asarray(mesh.elements)
    if elements.shape[1] == 3:
        if mesh.thickness is None:
            raise ValueError(f"shell mesh {mesh.name!r} declares no thickness")
        return gs.materials.FEM.Cloth(
            E=float(mesh.youngs_modulus),
            nu=float(mesh.poisson_ratio),
            rho=float(mesh.density),
            thickness=float(mesh.thickness),
        )
    return gs.materials.FEM.Elastic(
        E=float(mesh.youngs_modulus),
        nu=float(mesh.poisson_ratio),
        rho=float(mesh.density),
    )


def add_declared_fem_entity(
    gs: Any,
    scene: Any,
    mesh: DeformableMesh,
    entity_index: int,
    name: str,
) -> Any:
    """Register one declared-topology FEM entity exactly as ``FEMSolver.add_entity`` would.

    The material registration, offset bookkeeping and solver append mirror the
    1.3.3 ``FEMSolver.add_entity``; only the entity class differs. A Genesis
    release that changes those internals fails closed through
    ``_require_genesis_fem_shape`` or an ``AttributeError`` here, never silently.
    """
    _require_genesis_fem_shape(gs)
    solver = scene.sim.fem_solver
    material = fem_material(gs, mesh)
    registered = None
    for existing in solver._mats:
        if material == existing:
            material.idx = existing.idx
            registered = existing
            break
    # Material dispatch tables are per material instance in 1.3.3: the solver
    # appends one entry per entity and indexes it by ``material.idx``, so an
    # equal material reuses the idx but still appends its own entry.
    if registered is None:
        material.idx = len(solver._mats_idx)
        solver._mats_idx.append(material.idx)
    solver._mats.append(material)
    solver._mats_update_stress.append(material.update_stress)
    solver._mats_compute_energy_gradient_hessian.append(material.compute_energy_gradient_hessian)
    solver._mats_compute_energy.append(material.compute_energy)
    entity_cls = make_fem_entity_class(gs, mesh.vertices, mesh.elements)
    entity = entity_cls(
        scene=scene,
        solver=solver,
        material=material,
        # Placeholder morph: FEMEntity reads only its pose offsets in
        # ``instantiate``; it never enters the rigid solver, and Genesis requires
        # visualization or collision to stay enabled on a primitive.
        morph=gs.morphs.Box(
            pos=(0.0, 0.0, 0.0),
            size=(0.01, 0.01, 0.01),
            fixed=True,
            visualization=True,
            collision=False,
        ),
        surface=gs.surfaces.Default(),
        idx=entity_index,
        v_start=solver.n_vertices,
        el_start=solver.n_elements,
        s_start=solver.n_surfaces,
        vvert_start=solver.n_vverts,
        vface_start=solver.n_vfaces,
        name=name,
    )
    solver._entities.append(entity)
    scene.sim._entities.append(entity)
    return entity
