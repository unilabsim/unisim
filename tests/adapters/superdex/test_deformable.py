"""Standalone FEM meshes on the SuperDex adapter (CPU, superdex-uni 1.3.0)."""

from __future__ import annotations

import numpy as np
import pytest

from unisim import DeformableSceneCfg, DeformableState, get_deformable_capabilities
from unisim.backend.superdex.deformable import SuperdexDeformableBackend, _quat_to_matrix
from unisim.capabilities import SupportLevel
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
        "veil",
        np.array([[0.0, 0.0, 0.2], [0.1, 0.0, 0.2], [0.1, 0.1, 0.2], [0.0, 0.1, 0.2]]),
        np.array([[0, 1, 2], [0, 2, 3]]),
        thickness=0.002,
    )


def test_capabilities_declare_the_superdex_fem_profile():
    report = get_deformable_capabilities("superdex")
    assert report.get("deformable.volume").support is SupportLevel.EXACT
    assert report.get("deformable.surface").support is SupportLevel.UNSUPPORTED
    assert report.get("deformable.state.host").support is SupportLevel.APPROXIMATE
    assert report.get("deformable.state.velocity").support is SupportLevel.APPROXIMATE
    assert report.get("deformable.force.host").support is SupportLevel.UNSUPPORTED
    assert report.get("deformable.reset.selected").support is SupportLevel.EXACT


def test_quaternion_rotation_matches_superdex_convention():
    # SuperDex Quaternion.tolist() is [x, y, z, w]; Rx(90 deg) maps local +y to world +z.
    rotation = _quat_to_matrix((np.sin(np.pi / 4), 0.0, 0.0, np.cos(np.pi / 4)))
    np.testing.assert_allclose(rotation @ np.array([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(_quat_to_matrix((0.0, 0.0, 0.0, 1.0)), np.eye(3), atol=1e-7)


def test_shell_meshes_fail_closed_before_engine_load():
    with pytest.raises(NotImplementedError, match="tetrahedral"):
        SuperdexDeformableBackend(DeformableSceneCfg(meshes=(_sheet(),)), 1, 0.01)


def test_invalid_material_model_is_rejected():
    with pytest.raises(ValueError, match="material_model"):
        SuperdexDeformableBackend(
            DeformableSceneCfg(meshes=(_tet(),)), 1, 0.01, material_model="ogden"
        )


@pytest.fixture
def backend():
    pytest.importorskip("superdex.physics")
    pytest.importorskip("superdex.robotics")
    instance = SuperdexDeformableBackend(DeformableSceneCfg(meshes=(_tet(),)), 2, 0.005)
    try:
        yield instance
    finally:
        instance.close()


def test_tet_falls_under_gravity_and_tracks_root_motion(backend):
    rest = backend.get_deformable_state("ball").positions.copy()
    np.testing.assert_allclose(rest, np.broadcast_to(_tet().vertices, (2, 4, 3)), atol=1e-5)
    backend.step(40)
    state = backend.get_deformable_state("ball")
    # SuperDex composes actor-frame node positions with the root transform, so
    # free fall shows up in the published world positions even though the local
    # coordinates barely move.
    assert state.positions[:, :, 2].mean() < rest[:, :, 2].mean() - 1e-3
    assert np.isfinite(state.velocities).all()
    # Velocities are a backward finite difference, so they are negative while falling.
    assert (state.velocities[:, :, 2] < 0).all()


def test_selected_reset_restores_only_the_requested_rows(backend):
    backend.step(20)
    moved = backend.get_deformable_state("ball").positions.copy()
    backend.reset(env_ids=np.array([1]))
    after = backend.get_deformable_state("ball").positions
    np.testing.assert_allclose(after[1], _tet().vertices, atol=1e-5)
    np.testing.assert_allclose(after[0], moved[0], atol=1e-6)


def test_nodal_forces_are_refused(backend):
    with pytest.raises(NotImplementedError, match="nodal forces"):
        backend.set_deformable_nodal_force("ball", np.zeros((2, 4, 3), dtype=np.float32))


def test_state_commits_round_trip_through_the_actor_frame(backend):
    target = np.broadcast_to(_tet().vertices, (2, 4, 3)).copy()
    target[:, :, 2] += 0.05
    backend.set_deformable_state({"ball": DeformableState(target, np.zeros_like(target))})
    backend.step(1)
    # One 5 ms step of gravity moves the body by well under a millimetre.
    np.testing.assert_allclose(
        backend.get_deformable_state("ball").positions, target, atol=2e-3
    )
