"""End-to-end Genesis FEM: declared tet falls under gravity and couples to a plane."""

from __future__ import annotations

import numpy as np
import pytest

from unisim.backend.genesis.deformable import add_declared_fem_entity
from unisim.scene.deformables import DeformableMesh


def test_declared_tet_falls_under_gravity():
    gs = pytest.importorskip("genesis")
    pytest.importorskip("quadrants")
    tet = DeformableMesh(
        "ball",
        np.array([[0.0, 0.0, 0.1], [0.03, 0.0, 0.1], [0.0, 0.03, 0.1], [0.0, 0.0, 0.16]]),
        np.array([[0, 1, 2, 3]]),
        youngs_modulus=1.0e4,
        poisson_ratio=0.3,
        density=500.0,
    )
    gs.init(backend=gs.cpu, logging_level="error")
    try:
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=0.005, substeps=2, gravity=(0, 0, -9.81)),
            fem_options=gs.options.FEMOptions(use_implicit_solver=True),
        )
        scene.add_entity(gs.morphs.Plane())
        entity = add_declared_fem_entity(gs, scene, tet, entity_index=1, name="ball")
        scene.build(n_envs=1)
        pos = np.zeros((1, 4, 3), dtype=np.float32)
        vel = np.zeros((1, 4, 3), dtype=np.float32)
        active = np.zeros((1, 1), dtype=np.int32)
        entity.get_frame(entity._sim.cur_substep_local, pos, vel, active)
        rest_z = pos[0, :, 2].copy()
        for _ in range(40):
            scene.step()
        entity.get_frame(entity._sim.cur_substep_local, pos, vel, active)
        # 0.4 s of free fall would be ~0.78 m; a stiff tet landing on the plane
        # only needs to have left its rest height and stopped above z=0.
        assert pos[0, :, 2].mean() < rest_z.mean() - 1e-3, pos[0]
        assert pos[0, :, 2].min() >= -0.05, pos[0]
        assert np.isfinite(vel).all()
    finally:
        gs.destroy()
