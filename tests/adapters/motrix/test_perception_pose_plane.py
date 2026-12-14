"""Motrix perception chain over the canonical scene: native ray projection and pose plane."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("motrixsim")

torch = pytest.importorskip("torch")

from unisim import FakeRayCaster, MotrixBackend, SupportLevel  # noqa: E402
from unisim.backend.base import TensorExecution  # noqa: E402
from unisim.backend.motrix.ray_scene import (  # noqa: E402
    motrix_scene_model_view,
    ray_collision_from_motrix_scene,
)
from unisim.conformance import (  # noqa: E402
    assert_body_pose_provider_conformance,
    assert_perception_stack_conformance,
)
from unisim.errors import UnsupportedCapabilityError  # noqa: E402
from unisim.perception import (  # noqa: E402
    CONTRACT_BODIES,
    CONTRACT_QPOS,
    CONTRACT_SCENE_XML,
    contract_pose,
    require_perception_support,
)
from unisim.scene import SceneCfg  # noqa: E402

COUNT = len(CONTRACT_QPOS)


@pytest.fixture
def backend(tmp_path: Path) -> MotrixBackend:
    model_path = tmp_path / "contract.xml"
    model_path.write_text(CONTRACT_SCENE_XML, encoding="utf-8")
    result = MotrixBackend(SceneCfg(str(model_path)), num_envs=COUNT, sim_dt=0.002)
    try:
        yield result
    finally:
        result.close()


def _state_callables(backend: MotrixBackend):
    widths = backend.get_public_state_widths()
    columns = np.asarray(backend.get_joint_state_qpos_indices(("slide", "yaw")), dtype=np.intp)

    def commit(rows: np.ndarray, contract: np.ndarray | None) -> None:
        qpos = torch.zeros((rows.size, widths.nq), dtype=torch.float32)
        if contract is not None:
            qpos[:, torch.from_numpy(columns)] = torch.tensor(contract, dtype=torch.float32)
        qvel = torch.zeros((rows.size, widths.nv), dtype=torch.float32)
        backend.set_state_tensor(torch.tensor(rows, dtype=torch.int64), qpos, qvel)

    def set_qpos(contract: np.ndarray) -> None:
        commit(np.arange(COUNT), contract)

    def reset(env_ids: np.ndarray | None) -> None:
        commit(np.arange(COUNT) if env_ids is None else np.asarray(env_ids), None)

    return set_qpos, reset


def test_motrix_passes_the_frozen_ray_vectors_through_the_reference_consumer(
    backend: MotrixBackend,
) -> None:
    """A real engine serves the same ray chain the fake producer serves."""
    capabilities = backend.get_perception_capabilities()
    require_perception_support(capabilities, "ray_collision", "body_pose")
    assert_perception_stack_conformance(
        backend,
        *_state_callables(backend),
        ray_caster=lambda collision: FakeRayCaster(num_envs=COUNT, num_rays=9, collision=collision),
        device="cpu",
    )


def test_native_reader_matches_the_backend_projection(backend: MotrixBackend) -> None:
    view = motrix_scene_model_view(backend._model, link_names=("table", "base"))
    assert view.nbody == 3
    assert view.body_names == ("world", "table", "base")
    # floor plane, table box, the visual-only ball, and the collision pad.
    np.testing.assert_array_equal(view.geom_type, [0, 6, 2, 6])
    np.testing.assert_array_equal(view.geom_bodyid, [0, 1, 2, 2])
    # Motrix keeps a plane's source size but collides with the infinite plane.
    np.testing.assert_array_equal(view.geom_size[0], 0.0)
    np.testing.assert_array_equal(view.body_parentid, [0, 0, 0])
    collision = ray_collision_from_motrix_scene(
        backend._model, link_names=("table", "base"), body_names=("base", "world")
    )
    assert collision.scene.body_names == ("base", "world")
    # Geoms keep their native order; the body axis is the caller's.
    assert collision.geom_names == ("floor", "pad")
    np.testing.assert_array_equal(collision.scene.geom_body_ids, [1, 0])
    np.testing.assert_array_equal(collision.body_parent_ids, [1, -1])


def test_pose_plane_publishes_the_contract_bodies(backend: MotrixBackend) -> None:
    assert backend.get_tensor_execution() is TensorExecution.HOST_BRIDGE
    assert_body_pose_provider_conformance(backend, device="cpu")
    set_qpos, _reset = _state_callables(backend)
    set_qpos(CONTRACT_QPOS)
    source = backend.bind_body_pose(CONTRACT_BODIES, device="cpu")
    view = source.pose_view()
    expected = contract_pose(CONTRACT_QPOS)
    positions = view.pos_w.numpy().astype(np.float64)
    quaternions = view.quat_w.numpy().astype(np.float64)
    for column, name in enumerate(CONTRACT_BODIES):
        np.testing.assert_allclose(positions[:, column], expected[name][0], atol=2e-5)
        np.testing.assert_allclose(quaternions[:, column], expected[name][1], atol=2e-5)


def test_capabilities_declare_the_motrix_gaps_before_any_call(backend: MotrixBackend) -> None:
    capabilities = backend.get_perception_capabilities()
    assert capabilities.get("perception.ray_collision.heightfield").support is SupportLevel.EXACT
    for feature in ("render_scene", "render_cameras", "ray_collision.mesh"):
        declaration = capabilities.get("perception." + feature)
        assert declaration.support is SupportLevel.UNSUPPORTED
        assert declaration.reason
    with pytest.raises(UnsupportedCapabilityError, match="render_scene"):
        require_perception_support(capabilities, "ray_collision", "render_scene")
    merged = backend.get_capabilities(profile=backend.get_import_report().profile)
    assert merged.get("perception.body_pose").support is SupportLevel.EXACT
    assert merged.get("perception.render_scene").support is SupportLevel.UNSUPPORTED
