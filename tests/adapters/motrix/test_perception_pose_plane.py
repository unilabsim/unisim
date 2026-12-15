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
    PerceptionStack,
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


def test_an_unnamed_link_takes_its_alias_on_the_shared_body_axis(tmp_path: Path) -> None:
    """Ray and pose agree on the body axis of every scene, with or without link names."""
    model_path = tmp_path / "unnamed.xml"
    model_path.write_text(
        CONTRACT_SCENE_XML.replace('<body name="table"', "<body"), encoding="utf-8"
    )
    backend = MotrixBackend(SceneCfg(str(model_path)), num_envs=COUNT, sim_dt=0.002)
    try:
        collision = backend.get_ray_collision_description()
        # Body 0 is the world and link i is body i + 1: the unnamed table
        # keeps its position on the axis under the alias of the MuJoCo family.
        assert collision.scene.body_names == ("world", "body_1", "base")
        assert backend.get_body_ids(("body_1", "base")).tolist() == [0, 1]
        source = backend.bind_body_pose(None, device="cpu")
        try:
            assert source.body_names == collision.scene.body_names
        finally:
            source.close()
        # The frozen pose and ray answers hold under the alias: the table row is
        # the authored quarter turn, and the pad is where env 1 slid it.
        set_qpos, _reset = _state_callables(backend)
        stack = PerceptionStack(
            backend,
            ray_caster=lambda collision: FakeRayCaster(
                num_envs=COUNT, num_rays=3, collision=collision
            ),
            device="cpu",
        )
        try:
            set_qpos(CONTRACT_QPOS)
            view = stack.publish()
            expected = contract_pose(CONTRACT_QPOS)
            for column, name in ((1, "table"), (2, "base")):
                np.testing.assert_allclose(
                    view.pos_w.numpy()[:, column], expected[name][0], atol=2e-5
                )
                np.testing.assert_allclose(
                    view.quat_w.numpy()[:, column], expected[name][1], atol=2e-5
                )
            result = stack.ray_caster.trace_tensor(
                torch.tensor(
                    [[[0.5, 0.0, 3.0], [-3.0, 3.0, 3.0], [-0.35, 0.0, 3.0]]] * COUNT,
                    dtype=torch.float32,
                ),
                torch.tensor([[[0.0, 0.0, -1.0]] * 3] * COUNT, dtype=torch.float32),
                6.0,
            )
        finally:
            stack.close()
        np.testing.assert_allclose(
            result.distance.numpy(),
            [[2.48, 3.0, 3.0], [2.48, 3.0, 2.65], [2.48, 3.0, 3.0], [2.48, 3.0, 3.0]],
            atol=2e-4,
        )
    finally:
        backend.close()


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


HEIGHTFIELD_XML = """
<mujoco>
  <asset>
    <hfield name="hill" nrow="4" ncol="4" size="1 1 0.5 0.1"
            elevation="0.2 0.3 0.4 0.5  0.3 0.6 0.5 0.3  0.4 0.5 0.8 0.4  0.2 0.3 0.4 0.6"/>
  </asset>
  <worldbody>
    <geom name="hill" type="hfield" hfield="hill" pos="0 5 0"/>
  </worldbody>
</mujoco>
"""


def _hill_rays() -> tuple[np.ndarray, np.ndarray]:
    """Unit rays that reach the hill from above, from below, and from every side."""
    rng = np.random.default_rng(632)
    origins, directions = [], []
    for start, direction in (
        ([0.0, 5.0, 3.0], [0.0, 0.0, -1.0]),
        ([0.0, 5.0, -3.0], [0.0, 0.0, 1.0]),
        ([-4.0, 5.0, 0.05], [1.0, 0.0, 0.0]),
        ([0.3, 9.0, 0.15], [0.0, -1.0, 0.0]),
        ([-0.1, 2.94, -1.5], [1.0, 1.0, 1.5]),
    ):
        origins.append(start)
        directions.append(direction)
    centre = np.array([0.0, 5.0, 0.3])
    for _ in range(160):
        start = centre + rng.normal(size=3) * np.array([3.0, 3.0, 2.0])
        origins.append(start)
        directions.append(centre + rng.normal(size=3) * np.array([1.0, 1.0, 0.6]) - start)
    raw = np.asarray(origins, dtype=np.float64), np.asarray(directions, dtype=np.float64)
    return raw[0], raw[1] / np.linalg.norm(raw[1], axis=1, keepdims=True)


def test_heightfield_rays_match_the_engine_from_every_side() -> None:
    """A heightfield is the double-sided top surface the engine raycasts: no wall, no base."""
    import motrixsim

    model = motrixsim.load_mjcf_str(HEIGHTFIELD_XML)
    collision = ray_collision_from_motrix_scene(model, link_names=())
    # A scene without a body is a world-only pose plane.
    assert collision.scene.body_names == ("world",)
    (hill,) = collision.meshes
    heights = np.asarray(model.get_hfield(0).height_matrix)
    # The top surface alone: every grid vertex once and two triangles per cell.
    assert hill.points.shape == (heights.size, 3)
    np.testing.assert_allclose(hill.points[:, 2].reshape(heights.shape), heights, atol=1e-7)
    assert hill.indices.size == 6 * (heights.shape[0] - 1) * (heights.shape[1] - 1)

    origins, directions = _hill_rays()
    caster = FakeRayCaster(num_envs=1, num_rays=len(origins), collision=collision)
    try:
        caster.materialize(collision.scene)
        caster.bind_pose_layout(collision.scene.body_names)
        result = caster.trace_tensor(
            torch.tensor(origins[None], dtype=torch.float32),
            torch.tensor(directions[None], dtype=torch.float32),
            30.0,
        )
        distance = result.distance.numpy()[0].astype(np.float64)
        hit = result.hit.numpy()[0]
    finally:
        caster.close()

    motrixsim.low.enable_immediate_raycast(model)
    data = motrixsim.SceneData(model)
    model.forward_kinematic(data)
    native = np.array(
        [
            float(model.raycast_closest(data, start, direction, 30.0)[0])
            for start, direction in zip(origins, directions, strict=True)
        ]
    )
    native_hit = np.isfinite(native)
    assert native_hit.any() and not native_hit.all()
    np.testing.assert_array_equal(hit, native_hit)
    np.testing.assert_allclose(distance[native_hit], native[native_hit], atol=2e-4)
