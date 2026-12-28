"""Native libuipc FEM contact and barrier coverage."""

from __future__ import annotations

import numpy as np
import pytest

from unisim import DeformableMesh
from unisim.backend.libuipc.fem import FemBatch
from unisim.backend.subprocess_ipc.cuda_ipc import CudaIpcError, get_device_identity


def test_scene_barrier_preserves_default_or_uses_common_explicit_radius() -> None:
    batch = object.__new__(FemBatch)
    config = {"contact": {"d_hat": 0.01}}

    def mesh(name, radius):
        return DeformableMesh(
            name,
            np.array([[0, 0, 0.3], [0.1, 0, 0.3], [0, 0.1, 0.3], [0, 0, 0.4]]),
            np.array([[0, 1, 2, 3]]),
            flex_radius=radius,
        )

    batch.meshes = {"first": mesh("first", None)}
    batch.configure_contact(config)
    assert config["contact"]["d_hat"] == 0.01
    batch.meshes["second"] = mesh("second", 0.0005)
    with pytest.raises(NotImplementedError, match="common flex_radius"):
        batch.configure_contact(config)
    batch.meshes["first"] = mesh("first", 0.0005)
    batch.configure_contact(config)
    assert config["contact"]["d_hat"] == 0.0005


def test_native_patch_preserves_row_order_and_reset_isolation():
    from types import SimpleNamespace
    from unittest.mock import Mock

    batch = object.__new__(FemBatch)
    rest = np.arange(12, dtype=np.float32).reshape(4, 3)
    batch.meshes = {"tet": SimpleNamespace(vertices=rest)}
    patches = [
        SimpleNamespace(positions=np.zeros_like(rest), velocities=np.zeros_like(rest), geometry=i)
        for i in range(3)
    ]
    batch._patches = {"tet": patches}
    batch.accessor = Mock()
    batch.write("tet", np.array([2, 0]), np.stack([rest + 1, rest + 2]), np.ones((2, 4, 3)))
    batch.reset(np.array([0]))
    assert [c.args[0] for c in batch.accessor.copy_from.call_args_list] == [2, 0, 0]
    np.testing.assert_array_equal(patches[0].positions, rest)
    assert not patches[0].velocities.any()
    np.testing.assert_array_equal(patches[2].positions, rest + 1)
    assert patches[2].velocities.all()


@pytest.fixture
def native_sdk():
    sdk = pytest.importorskip("uipc")
    try:
        get_device_identity(0)
    except CudaIpcError as exc:
        pytest.skip(f"libuipc CUDA runtime requires an available GPU: {exc}")
    return sdk


def test_native_affine_fem_contact_transfers_impulse(tmp_path, native_sdk):
    """Exercise the same native engine's two-way contact before articulation import."""
    sdk = native_sdk
    config = sdk.Scene.default_config()
    config["dt"] = 0.01
    config["gravity"] = [[0.0], [0.0], [0.0]]
    scene = sdk.Scene(config)
    vertices = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]])
    elements = np.array([[0, 1, 2, 3]], dtype=np.int32)
    rigid = sdk.geometry.tetmesh(vertices, elements)
    soft = sdk.geometry.tetmesh(vertices + [0.13, 0.0, 0.0], elements)
    for mesh in (rigid, soft):
        sdk.geometry.label_surface(mesh)
        sdk.geometry.label_triangle_orient(mesh)
    sdk.constitution.AffineBodyConstitution().apply_to(rigid, 1e8, 1000.0)
    sdk.constitution.StableNeoHookean().apply_to(
        soft, sdk.constitution.ElasticModuli.youngs_poisson(1e4, 0.3), 1000.0
    )
    scene.objects().create("affine").geometries().create(rigid)
    scene.objects().create("fem").geometries().create(soft)
    engine = sdk.Engine("cuda", str(tmp_path))
    world = sdk.World(engine)
    world.init(scene)
    assert world.is_valid()
    fem = world.features().find(sdk.core.FiniteElementStateAccessorFeature)
    affine = world.features().find(sdk.core.AffineBodyStateAccessorFeature)
    fem_state = fem.create_geometry()
    fem_state.vertices().create(sdk.builtin.position, np.zeros(3))
    velocities = sdk.view(fem_state.vertices().create(sdk.builtin.velocity, np.zeros(3)))
    fem.copy_to(fem_state)
    velocities.reshape(-1, 3)[:] = [-1.0, 0.0, 0.0]
    fem.copy_from(fem_state)
    affine_state = affine.create_geometry()
    rigid_velocity = sdk.view(
        affine_state.instances().create(sdk.builtin.velocity, np.zeros((4, 4)))
    )
    affine.copy_to(affine_state)
    np.testing.assert_allclose(rigid_velocity, 0.0, atol=1e-6)
    for _ in range(8):
        world.advance()
        assert world.is_valid() and engine.frame_stats()["converged"]
    fem.copy_to(fem_state)
    affine.copy_to(affine_state)
    assert velocities.reshape(-1, 3)[:, 0].mean() > -0.9
    assert rigid_velocity[0, 0, 3] < -0.1
