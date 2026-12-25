"""Declared-topology FEM entities on the Genesis adapter (CPU, 1.3.3)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from unisim.backend.genesis.deformable import (
    DeclaredTopologyUnsupportedError,
    add_declared_fem_entity,
    fem_material,
    make_fem_entity_class,
)
from unisim.scene.deformables import DeformableMesh


def _tet() -> DeformableMesh:
    return DeformableMesh(
        "ball",
        np.array([[0.0, 0.0, 0.1], [0.03, 0.0, 0.1], [0.0, 0.03, 0.1], [0.0, 0.0, 0.16]]),
        np.array([[0, 1, 2, 3]]),
        youngs_modulus=1.0e4,
        poisson_ratio=0.3,
        density=500.0,
    )


def _sheet() -> DeformableMesh:
    return DeformableMesh(
        "cloth",
        np.array([[0.0, 0.0, 0.2], [0.1, 0.0, 0.2], [0.1, 0.1, 0.2], [0.0, 0.1, 0.2]]),
        np.array([[0, 1, 2], [0, 2, 3]]),
        youngs_modulus=5.0e3,
        poisson_ratio=0.2,
        density=300.0,
        thickness=0.002,
    )


def test_material_maps_si_values_to_native_fem_types():
    gs = pytest.importorskip("genesis")
    elastic = fem_material(gs, _tet())
    assert type(elastic).__name__ == "Elastic"
    assert (elastic.E, elastic.nu, elastic.rho) == (1.0e4, 0.3, 500.0)
    cloth = fem_material(gs, _sheet())
    assert type(cloth).__name__ == "Cloth"
    assert (cloth.E, cloth.nu, cloth.rho, cloth.thickness) == (5.0e3, 0.2, 300.0, 0.002)


def test_declared_entity_keeps_vertex_order_and_elements():
    gs = pytest.importorskip("genesis")
    pytest.importorskip("quadrants")
    tet = _tet()
    cls = make_fem_entity_class(gs, tet.vertices, tet.elements)
    assert cls.__name__ == "DeclaredFEMEntity"

    # Build a tiny scene so the FEM solver exists, then register the declared entity.
    gs.init(backend=gs.cpu, logging_level="error")
    try:
        scene = gs.Scene(sim_options=gs.options.SimOptions(dt=0.005, substeps=1))
        scene.add_entity(gs.morphs.Plane())
        entity = add_declared_fem_entity(gs, scene, tet, entity_index=1, name="ball")
        assert entity.n_vertices == 4 and entity.n_elements == 1
        np.testing.assert_allclose(
            np.asarray(entity.init_positions.numpy()), tet.vertices, atol=1e-6
        )
        np.testing.assert_array_equal(entity.elems, tet.elements)
        # Surface triangles come from the declared tet, not from TetGen refinement.
        assert entity._n_surfaces == 4
        # One visual geom skins the solver vertices one-to-one so the rasterizer
        # can follow the declared mesh without a morph surface.
        assert len(entity.vgeoms) == 1 and entity.n_vverts == 4
        np.testing.assert_array_equal(entity.vgeoms[0].sim_verts_idx, np.arange(4))
        scene.build(n_envs=2)
        pos = np.zeros((2, 4, 3), dtype=np.float32)
        vel = np.zeros((2, 4, 3), dtype=np.float32)
        active = np.zeros((2, 1), dtype=np.int32)
        entity.get_frame(entity._sim.cur_substep_local, pos, vel, active)
        np.testing.assert_allclose(pos[0], tet.vertices, atol=1e-5)
        np.testing.assert_allclose(pos[1], tet.vertices, atol=1e-5)
    finally:
        gs.destroy()


def test_genesis_without_fem_surface_fails_closed(monkeypatch):
    pytest.importorskip("genesis")
    fake = SimpleNamespace()
    monkeypatch.setattr(
        "genesis.engine.entities.fem_entity.FEMEntity",
        type("FEMEntity", (), {"sample": None}),
        raising=False,
    )
    with pytest.raises(DeclaredTopologyUnsupportedError, match="1.3.3"):
        add_declared_fem_entity(fake, None, _tet(), entity_index=0, name="ball")
