"""Perception co-design contract: producer, reference consumer, and frozen vectors.

The canonical scene of :mod:`unisim.perception.contract_scene` is served by the
engine-free :class:`~unisim.backend.fake.FakeBackend` and by every MuJoCo-family
engine. These tests pin the fake producer against MuJoCo field by field, run
the frozen vectors through the reference consumer with the reference plugins,
and prove the vectors reject a plugin that drifts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import unisim  # noqa: E402
from unisim import (  # noqa: E402
    PERCEPTION_CONTRACT_VERSION,
    FakeBackend,
    FakeRayCaster,
    PerceptionStack,
    PoseTensorView,
    SupportLevel,
    require_perception_support,
)
from unisim.capabilities import get_adapter_capabilities  # noqa: E402
from unisim.capabilities.inventory import FEATURES  # noqa: E402
from unisim.conformance import (  # noqa: E402
    assert_body_pose_provider_conformance,
    assert_perception_stack_conformance,
)
from unisim.errors import UnsupportedCapabilityError  # noqa: E402
from unisim.perception import (  # noqa: E402
    CONTRACT_QPOS,
    CONTRACT_SCENE_XML,
    PERCEPTION_FEATURES,
    FakeBatchRenderer,
)
from unisim.perception.batch_render import RendererCapabilities  # noqa: E402

COUNT = len(CONTRACT_QPOS)


def make_fake() -> tuple[FakeBackend, object, object]:
    """Return a fake producer and the state callables the vectors need."""
    backend = FakeBackend(num_envs=COUNT, num_actuators=2, perception=True)

    def set_qpos(qpos: np.ndarray) -> None:
        backend._host_set_state(np.arange(COUNT), qpos=qpos)

    def reset(env_ids: np.ndarray | None) -> None:
        rows = np.arange(COUNT) if env_ids is None else np.asarray(env_ids)
        backend._host_set_state(rows, qpos=np.zeros((rows.size, 2)))

    return backend, set_qpos, reset


def make_caster(collision) -> FakeRayCaster:
    return FakeRayCaster(num_envs=COUNT, num_rays=9, collision=collision)


def make_renderer(scene) -> FakeBatchRenderer:
    return FakeBatchRenderer(num_envs=COUNT, num_cameras=1, width=64, height=64)


def test_perception_features_are_one_list_in_contract_and_inventory() -> None:
    inventory = {feature.removeprefix("perception.") for feature in FEATURES}
    assert {feature for feature, _method in PERCEPTION_FEATURES} <= inventory
    for adapter in ("mujoco", "mjwarp", "motrix", "genesis"):
        report = get_adapter_capabilities(adapter)
        for feature, _method in PERCEPTION_FEATURES:
            assert report.get("perception." + feature).support is not SupportLevel.UNKNOWN
    motrix = get_adapter_capabilities("motrix")
    assert motrix.get("perception.ray_collision").support is SupportLevel.EXACT
    assert motrix.get("perception.ray_collision.heightfield").support is SupportLevel.EXACT
    assert motrix.get("perception.ray_collision.mesh").support is SupportLevel.UNSUPPORTED
    assert motrix.get("perception.render_scene").support is SupportLevel.UNSUPPORTED
    assert motrix.get("perception.body_pose.transfer").support is SupportLevel.EXACT
    assert PERCEPTION_CONTRACT_VERSION == 1


def test_fake_backend_negotiates_its_perception_projections() -> None:
    served = FakeBackend(num_envs=2, num_actuators=2, perception=True)
    report = served.get_perception_capabilities()
    assert report.get("perception.body_pose").support is SupportLevel.EXACT
    assert report.get("perception.body_pose.static_bodies").support is SupportLevel.EXACT
    assert "host:" in report.get("perception.body_pose.transfer").reason
    for feature in ("ray_collision.mesh", "ray_collision.heightfield", "ray_geometry_state"):
        assert report.get("perception." + feature).support is SupportLevel.UNSUPPORTED
    require_perception_support(
        report, "body_pose", "ray_collision", "render_scene", "render_cameras"
    )
    with pytest.raises(UnsupportedCapabilityError, match="ray_collision.heightfield"):
        require_perception_support(report, "body_pose", "ray_collision.heightfield")
    # The same features ride on the general capability report of the instance.
    merged = served.get_capabilities()
    assert merged.get("perception.body_pose").support is SupportLevel.EXACT
    require_perception_support(merged, "body_pose", "render_scene")

    bare = FakeBackend(num_envs=2, num_actuators=2)
    assert bare.get_perception_capabilities().get("perception.body_pose").support is (
        SupportLevel.UNSUPPORTED
    )
    with pytest.raises(UnsupportedCapabilityError, match="perception=True"):
        require_perception_support(bare.get_perception_capabilities(), "body_pose")
    with pytest.raises(NotImplementedError, match="perception=True"):
        bare.get_ray_collision_description()
    assert bare.get_capabilities().get("perception.body_pose").support is SupportLevel.UNSUPPORTED


def test_pose_plane_publishes_the_contract_bodies_on_the_host() -> None:
    backend, set_qpos, _reset = make_fake()
    set_qpos(CONTRACT_QPOS)
    source = backend.bind_body_pose()
    assert source.body_names == ("world", "table", "base")
    view = source.pose_view()
    assert str(source.device) == "cpu" and view.pos_w.device.type == "cpu"
    assert view.pos_w.dtype == torch.float32
    # The static world and table never move; the table carries its quarter turn.
    np.testing.assert_allclose(view.pos_w[:, 0].numpy(), 0.0)
    assert np.allclose(view.pos_w[:, 1].numpy(), (0.5, 0.0, 0.0))
    assert np.allclose(view.quat_w[:, 1].numpy(), (0.5**0.5, 0.0, 0.0, 0.5**0.5))
    np.testing.assert_allclose(view.pos_w[:, 2, 0].numpy(), CONTRACT_QPOS[:, 0] - 1.0, atol=1e-6)
    np.testing.assert_allclose(
        view.quat_w[:, 2, 3].numpy(), np.sin(0.5 * CONTRACT_QPOS[:, 1]), atol=1e-6
    )
    before = source.transfer_stats["publication_count"]
    source.pose_view()
    assert source.transfer_stats["publication_count"] == before + 1
    with pytest.raises(ValueError, match="not supported"):
        backend.bind_body_pose(device="cuda")
    with pytest.raises(TypeError, match="takes no packet"):
        backend.bind_body_pose(packet=object())


def test_pose_provider_conformance_passes_on_the_fake_producer() -> None:
    assert_body_pose_provider_conformance(make_fake()[0])


@pytest.mark.parametrize("plugins", ["both", "ray", "render"])
def test_reference_plugins_pass_the_frozen_vectors(plugins: str) -> None:
    caster = make_caster if plugins in {"both", "ray"} else None
    renderer = make_renderer if plugins in {"both", "render"} else None
    assert_perception_stack_conformance(*make_fake(), ray_caster=caster, renderer=renderer)


def test_stack_binds_both_plugins_to_one_pose_plane() -> None:
    backend, set_qpos, _reset = make_fake()
    set_qpos(CONTRACT_QPOS)
    stack = PerceptionStack(backend, ray_caster=make_caster, renderer=make_renderer)
    try:
        # Render movers first, so the render layout is a zero-copy prefix.
        assert stack.body_names == ("base", "world", "table")
        assert stack.collision.scene.body_names == stack.body_names
        assert stack.render_scene.body_names == ("base",)
        view = stack.publish()
        prefix = view.select(stack.render_scene.body_names)
        assert prefix.pos_w.data_ptr() == view.pos_w.data_ptr()
        assert view.select(("world", "table")).pos_w.data_ptr() == (view.pos_w.data_ptr() + 3 * 4)
        with pytest.raises(ValueError):
            view.select(("world", "base"))
        # A missing body fails closed instead of silently gathering a partial run.
        with pytest.raises(ValueError):
            view.select(("base", "missing"))
        with pytest.raises(KeyError):
            view.select(("missing", "base"))
    finally:
        stack.close()
    stack.close()
    with pytest.raises(RuntimeError, match="closed"):
        stack.publish()
    with pytest.raises(RuntimeError, match="closed"):
        stack.rebuild()


class _YawFlippedCaster(FakeRayCaster):
    """A caster that reads every orientation as its conjugate."""

    def update_pose_tensor(self, pose: PoseTensorView) -> None:
        quat = pose.quat_w.clone()
        quat[..., 1:] *= -1.0
        super().update_pose_tensor(PoseTensorView(pose.body_names, pose.pos_w, quat))


def test_frozen_vectors_reject_a_plugin_that_flips_yaw() -> None:
    flipped = lambda collision: _YawFlippedCaster(  # noqa: E731
        num_envs=COUNT, num_rays=9, collision=collision
    )
    with pytest.raises(AssertionError):
        assert_perception_stack_conformance(*make_fake(), ray_caster=flipped)


class _NoPoseSyncRenderer:
    """A renderer of the NumPy profile only: no tensor pose sync."""

    def __init__(self, scene) -> None:
        self.scene = scene
        self.closed = False

    def get_render_capabilities(self) -> RendererCapabilities:
        return RendererCapabilities()

    def close(self) -> None:
        self.closed = True


def test_stack_fails_closed_before_binding_an_incompatible_plugin() -> None:
    backend, _set_qpos, _reset = make_fake()
    with pytest.raises(ValueError, match="ray caster, a batch renderer, or both"):
        PerceptionStack(backend)
    built: list[_NoPoseSyncRenderer] = []

    def make(scene) -> _NoPoseSyncRenderer:
        built.append(_NoPoseSyncRenderer(scene))
        return built[-1]

    with pytest.raises(UnsupportedCapabilityError, match="tensor pose sync"):
        PerceptionStack(backend, renderer=make)
    # The rejected plugin is released and no pose plane was bound.
    assert built and all(plugin.closed for plugin in built)
    with pytest.raises(UnsupportedCapabilityError, match="does not serve"):
        PerceptionStack(FakeBackend(num_envs=COUNT, num_actuators=2), ray_caster=make_caster)


def test_caster_rebuild_is_opt_in_and_the_fake_caster_supports_it() -> None:
    backend, _set_qpos, _reset = make_fake()
    collision = backend.get_ray_collision_description(("base", "world", "table"))
    caster = make_caster(collision)
    assert caster.get_ray_capabilities().supports_rebuild
    caster.materialize(collision.scene)
    caster.bind_pose_layout(("base", "world", "table"))
    rebuilt = backend.get_ray_collision_description()
    caster.rebuild(rebuilt)
    assert caster._scene is rebuilt.scene
    caster.close()
    caster.close()


def test_plugins_declare_the_perception_contract_version_or_warn(monkeypatch) -> None:
    import sys
    import types

    module = types.ModuleType("unisim_fake_plugin")
    module.create_ray_caster = lambda **kwargs: FakeRayCaster(
        kwargs["num_envs"], kwargs["num_rays"]
    )
    monkeypatch.setitem(
        sys.modules,
        "unisim_fake_plugin",
        module,
    )
    monkeypatch.setattr(
        unisim.perception.ray_query,
        "RAY_CASTER_SPECS",
        (unisim.PluginSpec("unisim_fake_plugin", "unisim_fake_plugin", "available"),),
    )
    with pytest.warns(DeprecationWarning, match="UNISIM_PERCEPTION_CONTRACT_VERSION"):
        unisim.create_ray_caster("unisim_fake_plugin", num_envs=COUNT, num_rays=9)
    module.UNISIM_PERCEPTION_CONTRACT_VERSION = PERCEPTION_CONTRACT_VERSION + 1
    with pytest.raises(unisim.BackendError, match="perception contract version"):
        unisim.create_ray_caster("unisim_fake_plugin", num_envs=COUNT, num_rays=9)


def _assert_same_collision(fake, real) -> None:
    assert fake.scene.body_names == real.scene.body_names
    assert fake.geom_names == real.geom_names
    assert tuple(tag[1:] for tag in fake.geom_tags) == tuple(tag[1:] for tag in real.geom_tags)
    np.testing.assert_array_equal(fake.body_parent_ids, real.body_parent_ids)
    assert fake.scene.geom_types == real.scene.geom_types
    for field in ("geom_sizes", "geom_local_pos", "geom_local_quat"):
        np.testing.assert_allclose(
            getattr(fake.scene, field), getattr(real.scene, field), atol=1e-6
        )
    np.testing.assert_array_equal(fake.scene.geom_body_ids, real.scene.geom_body_ids)


def test_fake_producer_matches_mujoco_on_the_contract_scene(tmp_path: Path) -> None:
    """The engine-free producer and a real engine read the same scene the same way."""
    pytest.importorskip("mujoco")
    from unisim import MuJoCoBackend
    from unisim.scene import SceneCfg

    model_path = tmp_path / "contract.xml"
    model_path.write_text(CONTRACT_SCENE_XML, encoding="utf-8")
    fake = FakeBackend(num_envs=COUNT, num_actuators=2, perception=True)
    real = MuJoCoBackend(
        SceneCfg(model_file=str(model_path)),
        num_envs=COUNT,
        sim_dt=0.01,
        base_name="base",
        add_body_sensors=True,
    )
    try:
        real.materialize()
        _assert_same_collision(
            fake.get_ray_collision_description(), real.get_ray_collision_description()
        )
        _assert_same_collision(
            fake.get_ray_collision_description(("base", "table")),
            real.get_ray_collision_description(("base", "table")),
        )
        fake_scene, real_scene = (
            fake.get_render_scene_description(),
            real.get_render_scene_description(),
        )
        assert fake_scene.body_names == real_scene.body_names
        assert fake_scene.geom_names == real_scene.geom_names
        assert fake_scene.geom_types == real_scene.geom_types
        for field in (
            "geom_sizes",
            "geom_local_pos",
            "geom_local_quat",
            "geom_colors",
        ):
            np.testing.assert_allclose(
                getattr(fake_scene, field), getattr(real_scene, field), atol=1e-6
            )
        np.testing.assert_array_equal(fake_scene.geom_body_ids, real_scene.geom_body_ids)
        for fake_camera, real_camera in zip(
            fake.get_render_cameras(("top", "side"), width=32, height=32),
            real.get_render_cameras(("top", "side"), width=32, height=32),
            strict=True,
        ):
            assert fake_camera.name == real_camera.name
            np.testing.assert_allclose(fake_camera.offset_pos, real_camera.offset_pos)
            np.testing.assert_allclose(fake_camera.offset_quat, real_camera.offset_quat)
            assert fake_camera.fov_y == real_camera.fov_y

        widths = real.get_public_state_widths()
        real.set_state_tensor(
            torch.arange(COUNT),
            torch.tensor(CONTRACT_QPOS, dtype=torch.float32),
            torch.zeros((COUNT, widths.nv), dtype=torch.float32),
        )
        fake._host_set_state(np.arange(COUNT), qpos=CONTRACT_QPOS)
        real_view = real.bind_body_pose().pose_view()
        fake_view = fake.bind_body_pose(real_view.body_names).pose_view()
        np.testing.assert_allclose(real_view.pos_w.numpy(), fake_view.pos_w.numpy(), atol=1e-6)
        np.testing.assert_allclose(real_view.quat_w.numpy(), fake_view.quat_w.numpy(), atol=1e-6)
        frames = real.get_ray_site_frames(("probe", "origin"))
        assert [(frame.site_name, frame.body_name) for frame in frames] == [
            ("probe", "base"),
            ("origin", "world"),
        ]
    finally:
        real.close()
