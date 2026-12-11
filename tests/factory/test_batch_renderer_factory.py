"""Factory dispatch coverage for the batch renderer plugin boundary."""

from __future__ import annotations

import importlib
import sys
import types

import numpy as np
import pytest

import unisim
from unisim import FakeBatchRenderer, RenderGeomType, RenderSceneDescription
from unisim.errors import BackendError
from unisim.optional import OptionalDependencyError

FAKE = {"num_envs": 1, "num_cameras": 1, "width": 8, "height": 8}


@pytest.fixture
def released_spatialrt(monkeypatch) -> None:
    """Dispatch the declared SpatialRT identity as if its plugin were released."""
    monkeypatch.setattr(
        importlib.import_module("unisim.factory"),
        "batch_renderer_spec",
        lambda name: unisim.BatchRendererSpec(name, name, "available"),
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


def test_manifest_declares_the_spatialrt_identity_as_planned():
    (spec,) = unisim.BATCH_RENDERER_SPECS
    assert (spec.name, spec.package, spec.status) == ("spatialrt", "spatialrt", "planned")
    assert unisim.batch_renderer_spec("spatialrt") is spec
    with pytest.raises(KeyError, match="unknown UniSim batch renderer"):
        unisim.batch_renderer_spec("nope")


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


def test_planned_renderer_fails_closed_before_any_import(monkeypatch):
    # The factory would import and accept this plugin if it got that far.
    module = types.ModuleType("spatialrt")
    module.create_batch_renderer = lambda **kwargs: FakeBatchRenderer(
        kwargs["num_envs"], kwargs["num_cameras"], kwargs["width"], kwargs["height"]
    )
    monkeypatch.setitem(sys.modules, "spatialrt", module)
    with pytest.raises(BackendError, match="status 'planned'"):
        unisim.create_batch_renderer("spatialrt", **FAKE)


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
    released_spatialrt,
    overrides: dict[str, object],
    error: type[Exception],
    match: str,
):
    # A missing plugin package would raise OptionalDependencyError; the shape check wins.
    monkeypatch.setitem(sys.modules, "spatialrt", None)
    with pytest.raises(error, match=match):
        unisim.create_batch_renderer("spatialrt", **{**FAKE, **overrides})


def test_spatialrt_fails_closed_without_package(monkeypatch, released_spatialrt):
    monkeypatch.setitem(sys.modules, "spatialrt", None)
    with pytest.raises(OptionalDependencyError, match="spatialrt"):
        unisim.create_batch_renderer("spatialrt", **FAKE)


def test_spatialrt_fails_closed_without_entry_point(monkeypatch, released_spatialrt):
    monkeypatch.setitem(sys.modules, "spatialrt", types.ModuleType("spatialrt"))
    with pytest.raises(OptionalDependencyError, match="create_batch_renderer"):
        unisim.create_batch_renderer("spatialrt", **FAKE)


def test_spatialrt_dispatch_uses_plugin_factory(monkeypatch, released_spatialrt):
    module = types.ModuleType("spatialrt")
    seen = {}

    def plugin_factory(num_envs, num_cameras, width, height, **kwargs):
        seen.update(
            num_envs=num_envs, num_cameras=num_cameras, width=width, height=height, **kwargs
        )
        return FakeBatchRenderer(num_envs, num_cameras, width, height)

    module.create_batch_renderer = plugin_factory
    monkeypatch.setitem(sys.modules, "spatialrt", module)
    renderer = unisim.create_batch_renderer(
        "spatialrt", num_envs=4, num_cameras=2, width=8, height=8, device="cuda:0"
    )
    assert isinstance(renderer, unisim.BatchRenderer)
    assert seen == {
        "num_envs": 4,
        "num_cameras": 2,
        "width": 8,
        "height": 8,
        "device": "cuda:0",
    }


def test_plugin_factory_must_return_a_batch_renderer(monkeypatch, released_spatialrt):
    module = types.ModuleType("spatialrt")
    module.create_batch_renderer = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "spatialrt", module)
    with pytest.raises(BackendError, match="not a unisim.BatchRenderer"):
        unisim.create_batch_renderer("spatialrt", **FAKE)


@pytest.mark.parametrize("attribute", ["num_envs", "num_cameras", "width", "height"])
def test_plugin_factory_must_honor_the_requested_shape(monkeypatch, released_spatialrt, attribute):
    module = types.ModuleType("spatialrt")

    def plugin_factory(**kwargs):
        return FakeBatchRenderer(**{**kwargs, attribute: 1})

    module.create_batch_renderer = plugin_factory
    monkeypatch.setitem(sys.modules, "spatialrt", module)
    with pytest.raises(BackendError, match=f"'{attribute}': 1") as info:
        unisim.create_batch_renderer("spatialrt", **{**FAKE, attribute: 2})
    assert "does not match the requested" in str(info.value)


def test_public_exports_resolve():
    namespace: dict[str, object] = {}
    exec("from unisim import *", {}, namespace)  # noqa: S102
    for name in (
        "BATCH_RENDERER_SPECS",
        "BatchRenderer",
        "BatchRendererSpec",
        "CameraAxes",
        "CameraSpec",
        "RenderGeomType",
        "RenderOutputSpec",
        "RenderResult",
        "RenderSceneDescription",
        "RenderTensorResult",
        "RendererCapabilities",
        "FakeBatchRenderer",
        "assert_batch_renderer_conformance",
        "batch_renderer_spec",
        "camera_axes_vectors",
        "create_batch_renderer",
        "require_camera_support",
        "require_render_scene_support",
    ):
        assert name in namespace, name


def test_scene_descriptor_round_trips_through_plain_numpy_containers():
    scene = RenderSceneDescription(
        body_names=(),
        geom_types=(RenderGeomType.PLANE,),
        geom_sizes=np.zeros((1, 3)),
        geom_local_pos=np.zeros((1, 3)),
        geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
        geom_body_ids=np.array([-1], dtype=np.intp),
        geom_colors=np.ones((1, 4), dtype=np.float32),
    )
    renderer = unisim.create_batch_renderer("fake", **FAKE)
    renderer.materialize(scene)
    renderer.bind_cameras((_camera(),))
    assert renderer.render().rgbd.shape == (1, 1, 8, 8, 4)
