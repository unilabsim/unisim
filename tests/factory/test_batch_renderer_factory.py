"""Factory dispatch coverage for the batch renderer plugin boundary."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

import unisim
from unisim import FakeBatchRenderer, GeomType, RenderSceneDescription
from unisim.errors import BackendError, OptionalDependencyError

FAKE = {"num_envs": 1, "num_cameras": 1, "width": 8, "height": 8}


@pytest.fixture
def planned_uniraster(monkeypatch) -> None:
    """Dispatch a declared renderer whose plugin package is not released."""
    monkeypatch.setattr(
        unisim.perception.batch_render,
        "BATCH_RENDERER_SPECS",
        (unisim.PluginSpec("uniraster", "uniraster", "planned"),),
    )


def _camera() -> unisim.CameraSpec:
    return unisim.CameraSpec(
        name="cam",
        width=8,
        height=8,
        fov_y=90.0,
        offset_pos=[0.0, 0.0, 2.0],
        offset_quat=[1.0, 0.0, 0.0, 0.0],
    )


def test_manifest_declares_the_uniraster_identity_as_available():
    (spec,) = unisim.BATCH_RENDERER_SPECS
    assert (spec.name, spec.package, spec.status) == ("uniraster", "uniraster", "available")
    assert unisim.batch_renderer_spec("uniraster") is spec
    with pytest.raises(KeyError, match="unknown UniSim batch renderer"):
        unisim.batch_renderer_spec("nope")


def test_plugin_discovery_reports_the_creation_blocker_without_importing(monkeypatch):
    description = unisim.describe_plugin(
        unisim.batch_renderer_spec("uniraster"), kind="batch renderer"
    )
    assert description.name == "uniraster"
    assert description.contract_version == unisim.PERCEPTION_CONTRACT_VERSION == 1
    assert "uniraster" not in sys.modules
    if description.installed_version is None:
        assert not description.creatable
        assert "which is not installed" in (description.blocker or "")
    else:
        assert description.blocker is None


def test_factory_builds_fake_renderer_with_the_requested_shape():
    renderer = unisim.create_batch_renderer(
        "fake", num_envs=2, num_cameras=3, width=16, height=12, max_rays_per_chunk=384
    )
    assert isinstance(renderer, FakeBatchRenderer)
    shape = (renderer.num_envs, renderer.num_cameras, renderer.width, renderer.height)
    assert shape == (2, 3, 16, 12)
    assert renderer.output_spec.shape == (2, 3, 12, 16, 4)
    assert renderer._chunk_rows == 384 // (16 * 12) == 2


def test_factory_rejects_unknown_renderer():
    with pytest.raises(ValueError, match="unknown UniSim batch renderer"):
        unisim.create_batch_renderer("nope")


def test_planned_renderer_fails_closed_before_any_import(monkeypatch, planned_uniraster):
    # The factory would import and accept this plugin if it got that far.
    module = types.ModuleType("uniraster")
    module.create_batch_renderer = lambda **kwargs: FakeBatchRenderer(
        kwargs["num_envs"], kwargs["num_cameras"], kwargs["width"], kwargs["height"]
    )
    monkeypatch.setitem(sys.modules, "uniraster", module)
    with pytest.raises(BackendError, match="status 'planned'"):
        unisim.create_batch_renderer("uniraster", **FAKE)


def _uniraster_module(monkeypatch, **attributes) -> types.ModuleType:
    module = types.ModuleType("uniraster")
    module.create_batch_renderer = lambda **kwargs: FakeBatchRenderer(
        kwargs["num_envs"], kwargs["num_cameras"], kwargs["width"], kwargs["height"]
    )
    for name, value in attributes.items():
        setattr(module, name, value)
    monkeypatch.setitem(sys.modules, "uniraster", module)
    return module


def test_plugin_declaring_the_perception_contract_version_is_created(monkeypatch):
    _uniraster_module(
        monkeypatch,
        **{unisim.PERCEPTION_CONTRACT_VERSION_ATTRIBUTE: unisim.PERCEPTION_CONTRACT_VERSION},
    )
    renderer = unisim.create_batch_renderer("uniraster", **FAKE)
    assert isinstance(renderer, unisim.BatchRenderer)


def test_plugin_without_a_contract_version_declaration_is_accepted_with_a_warning(monkeypatch):
    _uniraster_module(monkeypatch)
    with pytest.warns(DeprecationWarning, match=unisim.PERCEPTION_CONTRACT_VERSION_ATTRIBUTE):
        unisim.create_batch_renderer("uniraster", **FAKE)


@pytest.mark.parametrize("declared", [0, 2, "1", True])
def test_plugin_built_against_another_contract_version_fails_closed(monkeypatch, declared):
    _uniraster_module(monkeypatch, **{unisim.PERCEPTION_CONTRACT_VERSION_ATTRIBUTE: declared})
    with pytest.raises(BackendError, match="perception contract version"):
        unisim.create_batch_renderer("uniraster", **FAKE)


@pytest.mark.parametrize(
    "overrides, error, match",
    [
        ({"num_envs": True}, TypeError, "num_envs must be an integer"),
        ({"num_cameras": 0}, ValueError, "num_cameras must be positive"),
        ({"width": -1}, ValueError, "width must be positive"),
        ({"height": 2.5}, TypeError, "height must be an integer"),
    ],
)
def test_factory_validates_output_shape_before_plugin_import(
    monkeypatch,
    overrides: dict[str, object],
    error: type[Exception],
    match: str,
):
    # A missing plugin package would raise OptionalDependencyError; the shape check wins.
    monkeypatch.setitem(sys.modules, "uniraster", None)
    with pytest.raises(error, match=match):
        unisim.create_batch_renderer("uniraster", **{**FAKE, **overrides})


def test_uniraster_fails_closed_without_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "uniraster", None)
    with pytest.raises(OptionalDependencyError, match="uniraster"):
        unisim.create_batch_renderer("uniraster", **FAKE)


def test_uniraster_fails_closed_without_entry_point(monkeypatch):
    monkeypatch.setitem(sys.modules, "uniraster", types.ModuleType("uniraster"))
    with pytest.raises(OptionalDependencyError, match="create_batch_renderer"):
        unisim.create_batch_renderer("uniraster", **FAKE)


def test_uniraster_dispatch_uses_plugin_factory(monkeypatch):
    module = types.ModuleType("uniraster")
    seen = {}

    def plugin_factory(num_envs, num_cameras, width, height, **kwargs):
        seen.update(
            num_envs=num_envs, num_cameras=num_cameras, width=width, height=height, **kwargs
        )
        return FakeBatchRenderer(num_envs, num_cameras, width, height)

    module.create_batch_renderer = plugin_factory
    monkeypatch.setitem(sys.modules, "uniraster", module)
    renderer = unisim.create_batch_renderer(
        "uniraster", num_envs=4, num_cameras=2, width=8, height=8, device="cuda:0"
    )
    assert isinstance(renderer, unisim.BatchRenderer)
    assert seen == {
        "num_envs": 4,
        "num_cameras": 2,
        "width": 8,
        "height": 8,
        "device": "cuda:0",
    }


def test_plugin_factory_must_return_a_batch_renderer(monkeypatch):
    module = types.ModuleType("uniraster")
    module.create_batch_renderer = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "uniraster", module)
    with pytest.raises(BackendError, match="not a unisim.BatchRenderer"):
        unisim.create_batch_renderer("uniraster", **FAKE)


@pytest.mark.parametrize("attribute", ["num_envs", "num_cameras", "width", "height"])
def test_plugin_factory_must_honor_the_requested_shape(monkeypatch, attribute):
    module = types.ModuleType("uniraster")

    def plugin_factory(**kwargs):
        return FakeBatchRenderer(**{**kwargs, attribute: 1})

    module.create_batch_renderer = plugin_factory
    monkeypatch.setitem(sys.modules, "uniraster", module)
    with pytest.raises(BackendError, match=f"'{attribute}': 1") as info:
        unisim.create_batch_renderer("uniraster", **{**FAKE, attribute: 2})
    assert "does not match the requested" in str(info.value)


def test_public_exports_resolve():
    namespace: dict[str, object] = {}
    exec("from unisim import *", {}, namespace)  # noqa: S102
    for name in (
        "BATCH_RENDERER_SPECS",
        "BatchRenderer",
        "PluginSpec",
        "CameraSpec",
        "GeomType",
        "RenderOutputSpec",
        "RenderSceneDescription",
        "RenderTensorResult",
        "RendererCapabilities",
        "FakeBatchRenderer",
        "assert_batch_renderer_conformance",
        "batch_renderer_spec",
        "create_batch_renderer",
        "require_camera_support",
        "require_render_scene_support",
    ):
        assert name in namespace, name


def test_scene_descriptor_round_trips_through_plain_numpy_containers():
    pytest.importorskip("torch")
    scene = RenderSceneDescription(
        body_names=(),
        geom_types=(GeomType.PLANE,),
        geom_sizes=np.zeros((1, 3)),
        geom_local_pos=np.zeros((1, 3)),
        geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
        geom_body_ids=np.array([-1], dtype=np.intp),
        geom_colors=np.ones((1, 4), dtype=np.float32),
    )
    renderer = unisim.create_batch_renderer("fake", **FAKE)
    renderer.materialize(scene)
    renderer.bind_pose_layout(())
    renderer.bind_cameras((_camera(),))
    assert renderer.render_tensor().rgbd.shape == (1, 1, 8, 8, 4)
