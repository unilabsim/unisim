"""Contract tests for the backend-neutral batch camera-render protocol."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields, replace

import numpy as np
import pytest

from unisim import (
    BackendError,
    BatchRenderer,
    CameraAxes,
    CameraSpec,
    FakeBatchRenderer,
    GeomType,
    MeshDescription,
    RendererCapabilities,
    RenderResult,
    RenderSceneDescription,
    SiteFrameDescription,
    UnsupportedCapabilityError,
    assert_batch_renderer_conformance,
    camera_axes_vectors,
    require_camera_support,
    require_render_scene_support,
)

SIZE = 8
IDENTITY = [1.0, 0.0, 0.0, 0.0]
YAW_90 = [0.5**0.5, 0.0, 0.0, 0.5**0.5]
LOOK_NORTH = [0.5**0.5, 0.5**0.5, 0.0, 0.0]
FAR = 50.0
CENTER = (SIZE // 2, SIZE // 2)


_Rgba = tuple[float, float, float, float]


def _slab_scene(
    *, slab_color: _Rgba = (1.0, 0.0, 0.0, 1.0), with_ancestry: bool = True
) -> RenderSceneDescription:
    """A wide thin slab, owned by one dynamic body, over an infinite blue ground."""
    return RenderSceneDescription(
        body_names=("slab",),
        geom_types=(GeomType.PLANE, GeomType.BOX),
        geom_sizes=np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 0.1]]),
        geom_local_pos=np.zeros((2, 3)),
        geom_local_quat=np.tile(IDENTITY, (2, 1)),
        geom_body_ids=np.array([-1, 0], dtype=np.intp),
        geom_colors=np.array([(0.0, 0.0, 1.0, 1.0), slab_color], dtype=np.float32),
        geom_names=("ground", "slab"),
        body_parent_ids=np.array([-1], dtype=np.intp) if with_ancestry else None,
    )


def _robot_scene() -> RenderSceneDescription:
    """A red unit box on a dynamic body, a welded green lid child, and a blue ground.

    The box spans ``z`` in ``[0, 1]`` and the lid ``z`` in ``[1.0, 1.2]``.
    """
    return RenderSceneDescription(
        body_names=("robot", "lid"),
        geom_types=(GeomType.PLANE, GeomType.BOX, GeomType.BOX),
        geom_sizes=np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.1]]),
        geom_local_pos=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.0, 1.1]]),
        geom_local_quat=np.tile(IDENTITY, (3, 1)),
        geom_body_ids=np.array([-1, 0, 1], dtype=np.intp),
        geom_colors=np.array(
            [(0.0, 0.0, 1.0, 1.0), (1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0)], dtype=np.float32
        ),
        geom_names=("ground", "box", "lid"),
        body_parent_ids=np.array([-1, 0], dtype=np.intp),
    )


def _mesh_scene() -> RenderSceneDescription:
    """A dynamic body carrying one horizontal unit square at ``z = 0.5``."""
    return RenderSceneDescription(
        body_names=("square",),
        geom_types=(GeomType.MESH,),
        geom_sizes=np.zeros((1, 3)),
        geom_local_pos=np.zeros((1, 3)),
        geom_local_quat=np.array([IDENTITY]),
        geom_body_ids=np.array([0], dtype=np.intp),
        geom_colors=np.array([(1.0, 0.0, 0.0, 1.0)], dtype=np.float32),
        geom_names=("square",),
        meshes=(
            MeshDescription(
                "mesh:square",
                np.array(
                    [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [0.5, 0.5, 0.5]],
                    dtype=np.float32,
                ),
                np.array([0, 1, 3, 0, 3, 2], dtype=np.int32),
            ),
        ),
        geom_mesh_ids=np.array([0], dtype=np.intp),
        body_parent_ids=np.array([-1], dtype=np.intp),
    )


def _static_scene() -> RenderSceneDescription:
    """A static box whose top is at ``z = 0.6`` over an infinite ground."""
    return RenderSceneDescription(
        body_names=(),
        geom_types=(GeomType.PLANE, GeomType.BOX),
        geom_sizes=np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.1]]),
        geom_local_pos=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]]),
        geom_local_quat=np.tile(IDENTITY, (2, 1)),
        geom_body_ids=np.array([-1, -1], dtype=np.intp),
        geom_colors=np.array([(0.0, 0.0, 1.0, 1.0), (1.0, 0.0, 0.0, 1.0)], dtype=np.float32),
        geom_names=("ground", "box"),
    )


def _camera(name: str = "cam", **overrides: object) -> CameraSpec:
    """A camera two metres above the origin that looks straight down."""
    values: dict[str, object] = {
        "name": name,
        "width": SIZE,
        "height": SIZE,
        "fov_y": 90.0,
        "offset_pos": [0.0, 0.0, 2.0],
        "offset_quat": IDENTITY,
    }
    values.update(overrides)
    return CameraSpec(**values)  # type: ignore[arg-type]


def _side_camera(name: str = "side", **overrides: object) -> CameraSpec:
    """A camera three metres south of the origin that looks north along ``+Y``."""
    values: dict[str, object] = {
        "name": name,
        "offset_pos": [0.0, -3.0, 0.5],
        "offset_quat": LOOK_NORTH,
    }
    values.update(overrides)
    return _camera(**values)  # type: ignore[arg-type]


def _bound(
    num_envs: int, num_cameras: int, scene: RenderSceneDescription, *cameras: CameraSpec,
    max_rays_per_chunk: int | None = None,
) -> FakeBatchRenderer:
    options = {} if max_rays_per_chunk is None else {"max_rays_per_chunk": max_rays_per_chunk}
    renderer = FakeBatchRenderer(num_envs, num_cameras, SIZE, SIZE, **options)
    renderer.materialize(scene)
    renderer.bind_cameras(cameras)
    return renderer


def _center(values: np.ndarray) -> np.ndarray:
    """Index the center pixel of the trailing image axes."""
    return values[..., CENTER[0], CENTER[1]]


def _identity_quats(rows: int, bodies: int) -> np.ndarray:
    return np.tile(IDENTITY, (rows, bodies, 1))


class _RestrictedRenderer(BatchRenderer):
    """A minimal contract renderer that declares a static primitive scene only.

    It implements the abstract lifecycle and nothing else, so every optional
    operation it is asked for is the fail-closed default of the contract.
    """

    renderer_type = "restricted"

    _render_capabilities = RendererCapabilities(
        supports_host_readback=True,
        supports_primitives=True,
        supports_plane=True,
        camera_axes=(CameraAxes.OPENGL,),
    )

    def __init__(self, num_envs: int = 2, num_cameras: int = 1) -> None:
        self._shape = (num_envs, num_cameras, SIZE, SIZE)
        self._cameras: tuple[CameraSpec, ...] | None = None

    @property
    def num_envs(self) -> int:
        return self._shape[0]

    @property
    def num_cameras(self) -> int:
        return self._shape[1]

    @property
    def width(self) -> int:
        return SIZE

    @property
    def height(self) -> int:
        return SIZE

    def materialize(self, scene: RenderSceneDescription) -> None:
        self._require_scene_support(scene)

    def bind_cameras(self, cameras: Sequence[CameraSpec]) -> None:
        self._cameras = self._check_camera_binding(cameras)

    def render(
        self,
        env_ids: Sequence[int] | np.ndarray | None = None,
        env_origins: np.ndarray | None = None,
    ) -> RenderResult:
        rows = self._resolve_selected_rows(env_ids).size
        return RenderResult(rgbd=np.zeros((rows, self.num_cameras, SIZE, SIZE, 4), np.float32))

    def close(self) -> None:
        self._cameras = None


class _DeviceOnlyFakeRenderer(FakeBatchRenderer):
    _render_capabilities = replace(
        FakeBatchRenderer._render_capabilities,
        supports_host_readback=False,
        supports_pose_sync=False,
    )

    def render(self, *args: object, **kwargs: object) -> RenderResult:
        raise UnsupportedCapabilityError("device-only renderer has no host render profile")

    def update_pose(self, *args: object, **kwargs: object) -> None:
        raise UnsupportedCapabilityError("device-only renderer has no host pose profile")


class TestRenderSceneDescription:
    def test_construction_detaches_arrays_and_fills_identities(self) -> None:
        sizes = np.array([[1.0, 0.0, 0.0]])
        scene = RenderSceneDescription(
            body_names=("body",),
            geom_types=("sphere",),
            geom_sizes=sizes,
            geom_local_pos=np.zeros((1, 3)),
            geom_local_quat=np.array([IDENTITY]),
            geom_body_ids=np.array([0], dtype=np.int64),
            geom_colors=np.array([[1.0, 0.5, 0.0, 1.0]], dtype=np.float64),
        )
        assert scene.num_bodies == 1 and scene.num_geoms == 1 and scene.num_meshes == 0
        assert scene.geom_types == (GeomType.SPHERE,)
        assert scene.geom_names == ("geom_0",)
        assert scene.geom_tags == ((),)
        assert scene.geom_mesh_ids.tolist() == [-1]
        assert scene.body_parent_ids is None
        assert scene.approximations == ()
        assert scene.geom_colors.dtype == np.float32
        sizes[0, 0] = 2.0
        assert scene.geom_sizes[0, 0] == 1.0
        with pytest.raises(ValueError):
            scene.geom_sizes[0, 0] = 2.0

    @pytest.mark.parametrize(
        "field, value, match",
        [
            ("body_names", ("a", "a"), "body_names must be unique"),
            ("geom_types", ("cone",), "unknown render scene geom type"),
            ("geom_types", (), "at least one geom"),
            ("geom_sizes", np.array([[-1.0, 0.0, 0.0]]), "non-negative"),
            ("geom_local_quat", np.array([[2.0, 0.0, 0.0, 0.0]]), "unit wxyz"),
            ("geom_local_pos", np.zeros((1, 2)), r"geom_local_pos must have shape \(1, 3\)"),
            ("geom_body_ids", np.array([1]), r"outside \[-1, num_bodies\)"),
            ("geom_colors", np.array([[0.0, 0.0, 0.0, 1.2]]), r"lie in \[0, 1\]"),
            ("geom_names", ("a", "b"), "geom_names must match num_geoms exactly"),
            ("geom_tags", (("x", "x"),), "geom_tags must be unique"),
            ("body_parent_ids", np.array([0]), "acyclic"),
            ("approximations", ("x", "x"), "approximations must be unique"),
        ],
    )
    def test_rejects_invalid_input(self, field: str, value: object, match: str) -> None:
        values: dict[str, object] = {
            "body_names": ("body",),
            "geom_types": ("sphere",),
            "geom_sizes": np.ones((1, 3)),
            "geom_local_pos": np.zeros((1, 3)),
            "geom_local_quat": np.array([IDENTITY]),
            "geom_body_ids": np.array([0], dtype=np.intp),
            "geom_colors": np.ones((1, 4), dtype=np.float32),
        }
        values[field] = value
        with pytest.raises(ValueError, match=match):
            RenderSceneDescription(**values)  # type: ignore[arg-type]

    def test_rejects_duplicate_geom_names(self) -> None:
        with pytest.raises(ValueError, match="geom_names must be unique"):
            RenderSceneDescription(
                body_names=("body",),
                geom_types=("box", "box"),
                geom_sizes=np.ones((2, 3)),
                geom_local_pos=np.zeros((2, 3)),
                geom_local_quat=np.tile(IDENTITY, (2, 1)),
                geom_body_ids=np.array([-1, -1], dtype=np.intp),
                geom_colors=np.ones((2, 4), dtype=np.float32),
                geom_names=("same", "same"),
            )

    def test_mesh_mapping_is_cross_checked(self) -> None:
        mesh = _mesh_scene().meshes[0]
        common: dict[str, object] = {
            "body_names": ("square",),
            "geom_local_pos": np.zeros((1, 3)),
            "geom_local_quat": np.array([IDENTITY]),
            "geom_body_ids": np.array([0], dtype=np.intp),
            "geom_colors": np.ones((1, 4), dtype=np.float32),
        }
        with pytest.raises(ValueError, match="mesh geoms must reference a mesh"):
            RenderSceneDescription(geom_types=("mesh",), geom_sizes=np.zeros((1, 3)), **common)
        with pytest.raises(ValueError, match="non-mesh geoms must use -1"):
            RenderSceneDescription(
                geom_types=("box",),
                geom_sizes=np.ones((1, 3)),
                meshes=(mesh,),
                geom_mesh_ids=np.array([0], dtype=np.intp),
                **common,
            )
        with pytest.raises(ValueError, match="asset identities must be unique"):
            RenderSceneDescription(
                geom_types=("mesh",),
                geom_sizes=np.zeros((1, 3)),
                meshes=(mesh, mesh),
                geom_mesh_ids=np.array([0], dtype=np.intp),
                **common,
            )

    def test_feature_flags_follow_the_content(self) -> None:
        slab = _slab_scene()
        transparent = _slab_scene(slab_color=(1.0, 0.0, 0.0, 0.5))
        mesh = _mesh_scene()
        static = _static_scene()
        assert slab.has_plane and slab.has_primitives and slab.has_dynamic_bodies
        assert not slab.has_meshes and not slab.has_transparency
        assert transparent.has_transparency
        assert mesh.has_meshes and not mesh.has_primitives and not mesh.has_plane
        assert not static.has_dynamic_bodies and static.has_primitives

    def test_public_fields_avoid_engine_types(self) -> None:
        assert set(RenderSceneDescription.__dataclass_fields__) == {
            "body_names",
            "geom_types",
            "geom_sizes",
            "geom_local_pos",
            "geom_local_quat",
            "geom_body_ids",
            "geom_colors",
            "geom_names",
            "geom_tags",
            "meshes",
            "geom_mesh_ids",
            "body_parent_ids",
            "approximations",
        }
        assert {field.name for field in fields(CameraSpec)} == {
            "name",
            "width",
            "height",
            "fov_y",
            "offset_pos",
            "offset_quat",
            "axes",
            "mount_body",
            "mount_site",
            "far",
            "hidden_body_names",
            "hidden_geom_names",
        }


class TestCameraSpec:
    def test_normalizes_axes_and_hidden_names(self) -> None:
        camera = _camera(axes="opengl", hidden_body_names=("b", "a"), hidden_geom_names=("g",))
        assert camera.axes is CameraAxes.OPENGL
        assert camera.hidden_body_names == ("a", "b")
        assert camera.has_filter
        assert not _camera().has_filter
        for axes in ("ros", "mujoco"):
            with pytest.raises(ValueError, match="unknown camera axes"):
                _camera(axes=axes)

    @pytest.mark.parametrize(
        "overrides, error, match",
        [
            ({"width": 0}, ValueError, "must be positive"),
            ({"width": 8.0}, TypeError, "must be an integer"),
            ({"fov_y": 180.0}, ValueError, r"lie in \(0, 180\)"),
            ({"offset_quat": [2.0, 0.0, 0.0, 0.0]}, ValueError, "unit wxyz"),
            ({"offset_pos": [0.0, 0.0]}, ValueError, r"vector of shape \(3,\)"),
            ({"far": 0.0}, ValueError, "positive finite"),
            ({"far": 70000.0}, ValueError, "float16 finite range"),
            ({"mount_body": ""}, TypeError, "non-empty string or None"),
            ({"hidden_body_names": ("a", "a")}, ValueError, "must be unique"),
            ({"name": ""}, TypeError, "non-empty string"),
        ],
    )
    def test_rejects_invalid_input(
        self, overrides: dict[str, object], error: type[Exception], match: str
    ) -> None:
        with pytest.raises(error, match=match):
            _camera(**overrides)

    def test_site_mount_must_belong_to_the_mount_body(self) -> None:
        site = SiteFrameDescription("cam_site", "torso", [0.0, 0.0, 0.1], IDENTITY)
        assert _camera(mount_body="torso", mount_site=site).mount_site is site
        with pytest.raises(ValueError, match="must belong to mount_body"):
            _camera(mount_body="head", mount_site=site)
        with pytest.raises(TypeError, match="SiteFrameDescription"):
            _camera(mount_body="torso", mount_site="cam_site")

    def test_axes_vectors_are_image_axes(self) -> None:
        fwd, right, up = camera_axes_vectors(CameraAxes.OPENGL)
        np.testing.assert_allclose(fwd, [0.0, 0.0, -1.0])
        # (right, up, backward) is a right-handed orthonormal camera frame.
        np.testing.assert_allclose(np.cross(right, up), -fwd, atol=1e-12)
        np.testing.assert_allclose(np.cross(fwd, up), right, atol=1e-12)
        for axes in ("ros", "mujoco"):
            with pytest.raises(ValueError, match="unknown camera axes"):
                camera_axes_vectors(axes)


class TestRendererCapabilities:
    def test_default_declaration_is_valid_and_empty(self) -> None:
        capabilities = RendererCapabilities()
        assert not capabilities.supports_device_output and capabilities.torch_devices == ()
        assert capabilities.camera_chunking == "none" and capabilities.camera_axes == ()

    @pytest.mark.parametrize(
        "overrides, match",
        [
            ({"supports_variants": True}, "supports_variants is reserved"),
            ({"supports_dynamic_geometry": True}, "supports_dynamic_geometry is reserved"),
            ({"supports_device_output": True}, "requires the complete tensor render profile"),
            ({"torch_devices": ("cpu",)}, "if and only if device output"),
            ({"stream_event_ownership": "renderer"}, "must be 'caller' or None"),
            ({"supports_cuda_graph": True}, "requires supports_device_output"),
            ({"camera_chunking": "stream"}, "camera_chunking"),
            ({"camera_axes": ("opengl", "opengl")}, "must be unique"),
            ({"camera_axes": ("mujoco",)}, "unknown camera axes"),
            ({"min_depth": -1.0}, "non-negative and finite"),
        ],
    )
    def test_cross_validates_declaration(self, overrides: dict[str, object], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            RendererCapabilities(**overrides)  # type: ignore[arg-type]

    def test_device_profile_requires_caller_stream_and_valid_devices(self) -> None:
        profile: dict[str, object] = {
            "supports_pose_sync": True,
            "supports_tensor_pose_sync": True,
            "supports_tensor_render": True,
            "supports_device_output": True,
            "torch_devices": ("cuda:0",),
        }
        with pytest.raises(ValueError, match="requires caller stream_event_ownership"):
            RendererCapabilities(**profile)
        capabilities = RendererCapabilities(**profile, stream_event_ownership="caller")
        assert capabilities.torch_devices == ("cuda:0",)
        device_only = RendererCapabilities(
            supports_tensor_pose_sync=True,
            supports_tensor_render=True,
            supports_device_output=True,
            torch_devices=("cuda:0",),
            stream_event_ownership="caller",
        )
        assert not device_only.supports_host_readback
        assert not device_only.supports_pose_sync
        with pytest.raises(ValueError, match="invalid batch renderer Torch device"):
            RendererCapabilities(
                **{**profile, "torch_devices": ("cuda", "metal")}, stream_event_ownership="caller"
            )


class TestNegotiation:
    def test_scene_features_fail_closed_by_name(self) -> None:
        static_only = RendererCapabilities(
            supports_host_readback=True, supports_primitives=True, supports_plane=True
        )
        dynamic = RendererCapabilities(
            supports_host_readback=True,
            supports_primitives=True,
            supports_plane=True,
            supports_dynamic_bodies=True,
        )
        with pytest.raises(UnsupportedCapabilityError, match="dynamic bodies"):
            require_render_scene_support(static_only, _slab_scene())
        with pytest.raises(UnsupportedCapabilityError, match="transparency"):
            require_render_scene_support(dynamic, _slab_scene(slab_color=(1.0, 0.0, 0.0, 0.5)))
        with pytest.raises(UnsupportedCapabilityError, match="meshes"):
            require_render_scene_support(static_only, _mesh_scene())
        require_render_scene_support(dynamic, _slab_scene())
        with pytest.raises(TypeError, match="RenderSceneDescription"):
            require_render_scene_support(static_only, object())  # type: ignore[arg-type]

    def test_camera_axes_and_filters_fail_closed(self) -> None:
        capabilities = RendererCapabilities(camera_axes=("opengl",))
        require_camera_support(capabilities, (_camera(),))
        with pytest.raises(UnsupportedCapabilityError, match="'opengl' axis convention"):
            require_camera_support(RendererCapabilities(), (_camera(),))
        with pytest.raises(UnsupportedCapabilityError, match="per-camera filters"):
            require_camera_support(capabilities, (_camera(hidden_body_names=("slab",)),))
        require_camera_support(
            RendererCapabilities(camera_axes=("opengl",), supports_camera_filter=True),
            (_camera(hidden_geom_names=("slab",)),),
        )


class TestFakeBatchRenderer:
    @pytest.mark.parametrize("num_envs, num_cameras, size", [(3, 2, 8), (1, 1, 16), (5, 3, 4)])
    def test_conformance(self, num_envs: int, num_cameras: int, size: int) -> None:
        renderer = FakeBatchRenderer(num_envs, num_cameras, size, size)
        assert renderer.output_spec.shape == (num_envs, num_cameras, size, size, 4)
        assert renderer.get_render_capabilities().camera_chunking == "fixed"
        assert_batch_renderer_conformance(renderer)

    def test_device_only_conformance(self) -> None:
        pytest.importorskip("torch")
        renderer = _DeviceOnlyFakeRenderer(2, 1, SIZE, SIZE)
        assert_batch_renderer_conformance(renderer)

    @pytest.mark.parametrize(
        "overrides, error, match",
        [
            ({"num_envs": 0}, ValueError, "must be positive"),
            ({"num_cameras": True}, TypeError, "must be an integer"),
            ({"width": 2.5}, TypeError, "must be an integer"),
            ({"max_rays_per_chunk": 0}, ValueError, "must be positive"),
        ],
    )
    def test_constructor_fixes_the_shape(
        self, overrides: dict[str, object], error: type[Exception], match: str
    ) -> None:
        values: dict[str, object] = {"num_envs": 1, "num_cameras": 1, "width": 8, "height": 8}
        values.update(overrides)
        with pytest.raises(error, match=match):
            FakeBatchRenderer(**values)  # type: ignore[arg-type]

    def test_lifecycle_ordering(self) -> None:
        renderer = FakeBatchRenderer(2, 1, SIZE, SIZE)
        with pytest.raises(BackendError, match="materialized"):
            renderer.render()
        renderer.materialize(_slab_scene())
        with pytest.raises(BackendError, match="already materialized"):
            renderer.materialize(_slab_scene())
        with pytest.raises(BackendError, match="bind_cameras"):
            renderer.render()
        renderer.bind_cameras((_camera(),))
        with pytest.raises(BackendError, match="bind_pose_layout"):
            renderer.render_tensor()
        assert renderer.render().rgbd.shape == (2, 1, SIZE, SIZE, 4)
        renderer.close()
        renderer.close()
        for call in (
            renderer.render,
            lambda: renderer.bind_cameras((_camera(),)),
            lambda: renderer.materialize(_slab_scene()),
        ):
            with pytest.raises(BackendError, match="closed"):
                call()

    def test_depth_is_analytic_and_clipped_exactly_at_far(self) -> None:
        renderer = _bound(2, 2, _slab_scene(), _camera("a"), _camera("b"))
        result = renderer.render()
        assert isinstance(result, RenderResult) and result.rgbd.dtype == np.float32
        assert result.rgbd.shape == (2, 2, SIZE, SIZE, 4)
        # The slab top hangs 1.9 metres below the camera and hides the ground.
        np.testing.assert_allclose(result.depth, 1.9, atol=1e-9)
        # It faces the camera headlight at full intensity.
        np.testing.assert_allclose(
            result.rgb, np.tile([1.0, 0.0, 0.0], (2, 2, SIZE, SIZE, 1)), atol=1e-6
        )
        np.testing.assert_array_equal(result.rgb, result.rgbd[..., :3])
        np.testing.assert_array_equal(result.depth, result.rgbd[..., 3])
        renderer.bind_cameras((_camera("far", far=1.5), _camera("clipped", far=1.5)))
        np.testing.assert_allclose(renderer.render().depth, 1.5, atol=1e-9)

    def test_rows_follow_the_selection_order(self) -> None:
        renderer = _bound(3, 1, _slab_scene(), _camera())
        lift = np.zeros((3, 1, 3))
        lift[1, 0, 2] = 1.0
        lift[2, 0, 2] = -1.0
        renderer.update_pose(lift, _identity_quats(3, 1))
        full = _center(renderer.render().depth[:, 0])
        # A slab lowered below the ground plane is hidden by the ground.
        np.testing.assert_allclose(full, [1.9, 0.9, 2.0], atol=1e-9)
        selected = renderer.render(env_ids=[2, 0])
        assert selected.rgbd.shape == (2, 1, SIZE, SIZE, 4)
        np.testing.assert_allclose(_center(selected.depth[:, 0]), [2.0, 1.9], atol=1e-9)
        with pytest.raises(ValueError, match="distinct and in range"):
            renderer.render(env_ids=[0, 0])

    def test_env_origins_place_every_environment(self) -> None:
        renderer = _bound(3, 1, _slab_scene(), _camera())
        origins = np.zeros((3, 3))
        origins[:, 0] = [4.0, -2.0, 9.0]
        origins[2, 2] = 3.0
        np.testing.assert_allclose(renderer.render(env_origins=origins).depth, 1.9, atol=1e-9)
        with pytest.raises(ValueError, match=r"env_origins must have shape \(3, 3\)"):
            renderer.render(env_origins=np.zeros((2, 3)))

    def test_body_mounted_camera_follows_the_pose(self) -> None:
        renderer = _bound(2, 1, _robot_scene(), _side_camera(mount_body="robot"))
        before = renderer.render()
        np.testing.assert_allclose(before.depth[0, 0][CENTER], 2.5, atol=1e-9)
        np.testing.assert_allclose(before.rgb[0, 0][CENTER], [1.0, 0.0, 0.0], atol=1e-9)

        # Translate both bodies and yaw them by 90 degrees, as one rigid robot.
        moved = np.tile([1.0, -4.0, 0.0], (2, 2, 1))
        turned = np.tile(YAW_90, (2, 2, 1))
        renderer.update_pose(moved, turned)
        after = renderer.render()
        # The camera is rigidly attached at the same height, so the image is unchanged.
        np.testing.assert_allclose(_center(after.depth[:, 0]), 2.5, atol=1e-9)
        np.testing.assert_allclose(
            after.depth[:, 0], np.broadcast_to(before.depth[0, 0], (2, SIZE, SIZE)), atol=1e-9
        )

    def test_site_mount_composes_into_the_body_frame(self) -> None:
        site = SiteFrameDescription("cam_site", "robot", [0.0, -3.0, 0.5], IDENTITY)
        via_site = _camera(
            "site",
            offset_pos=[0.0, 0.0, 0.0],
            offset_quat=LOOK_NORTH,
            mount_body="robot",
            mount_site=site,
        )
        renderer = _bound(1, 2, _robot_scene(), via_site, _side_camera("body", mount_body="robot"))
        depth = renderer.render().depth
        np.testing.assert_allclose(depth[0, 0], depth[0, 1], atol=1e-9)
        np.testing.assert_allclose(depth[0, 0][CENTER], 2.5, atol=1e-9)
        with pytest.raises(BackendError, match="bind_pose_layout"):
            renderer.render_tensor()

    def test_cameras_may_differ_in_fov(self) -> None:
        renderer = _bound(
            1,
            2,
            _robot_scene(),
            _side_camera("wide", fov_y=90.0),
            _side_camera("narrow", fov_y=20.0),
        )
        depth = renderer.render().depth[0]
        np.testing.assert_allclose(depth[:, CENTER[0], CENTER[1]], [2.5, 2.5], atol=1e-9)
        # The top row looks above the box for the wide camera only.
        assert depth[0, 0, 0] == FAR and depth[1, 0, 0] < FAR

    def test_camera_binding_fails_closed(self) -> None:
        renderer = FakeBatchRenderer(2, 2, SIZE, SIZE)
        renderer.materialize(_slab_scene())
        with pytest.raises(ValueError, match="exactly 2 cameras"):
            renderer.bind_cameras((_camera(),))
        with pytest.raises(ValueError, match="unique"):
            renderer.bind_cameras((_camera("a"), _camera("a")))
        with pytest.raises(ValueError, match="requests 4x8"):
            renderer.bind_cameras((_camera("a"), _camera("b", width=4)))
        with pytest.raises(TypeError, match="CameraSpec"):
            renderer.bind_cameras(("cam", "cam"))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="mounts body 'arm'"):
            renderer.bind_cameras((_camera(mount_body="arm"), _camera("b")))
        with pytest.raises(ValueError, match="absent from the scene"):
            renderer.bind_cameras((_camera(hidden_geom_names=("wall",)), _camera("b")))
        with pytest.raises(ValueError, match="absent from the scene"):
            renderer.bind_cameras((_camera(hidden_body_names=("arm",)), _camera("b")))

        no_ancestry = FakeBatchRenderer(1, 1, SIZE, SIZE)
        no_ancestry.materialize(_slab_scene(with_ancestry=False))
        with pytest.raises(UnsupportedCapabilityError, match="body_parent_ids"):
            no_ancestry.bind_cameras((_camera(hidden_body_names=("slab",)),))

    def test_hidden_bodies_hide_the_whole_subtree(self) -> None:
        renderer = _bound(
            1,
            4,
            _robot_scene(),
            _camera("open", offset_pos=[0.0, 0.0, 3.0]),
            _camera("robot", offset_pos=[0.0, 0.0, 3.0], hidden_body_names=("robot",)),
            _camera("lid", offset_pos=[0.0, 0.0, 3.0], hidden_body_names=("lid",)),
            _camera("geom", offset_pos=[0.0, 0.0, 3.0], hidden_geom_names=("box",)),
        )
        rgb = renderer.render()
        # Seen from 3 metres: the lid top is at 1.2, the box top at 1.0, the ground at 0.
        np.testing.assert_allclose(
            rgb.depth[0, :, CENTER[0], CENTER[1]], [1.8, 3.0, 2.0, 1.8], atol=1e-9
        )
        np.testing.assert_allclose(
            rgb.rgb[0, :, CENTER[0], CENTER[1]],
            [[0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0]],
            atol=1e-6,
        )

    def test_mesh_scene_renders_exact_faces(self) -> None:
        renderer = _bound(1, 1, _mesh_scene(), _camera())
        depth = renderer.render().depth[0, 0]
        np.testing.assert_allclose(depth[CENTER], 1.5, atol=1e-9)
        assert depth[0, 0] == FAR, "the corner ray passes the unit square"

    def test_chunking_is_invisible_in_the_output(self) -> None:
        single = _bound(5, 2, _robot_scene(), _side_camera("a"), _camera("b"))
        chunked = _bound(
            5,
            2,
            _robot_scene(),
            _side_camera("a"),
            _camera("b"),
            max_rays_per_chunk=2 * SIZE * SIZE,
        )
        assert single._chunk_rows > 5 and chunked._chunk_rows == 2
        lift = np.arange(5.0).reshape(5, 1, 1) * np.ones((5, 2, 3)) * [1.0, 0.0, 0.2]
        origins = np.arange(15.0).reshape(5, 3) * [1.0, 0.5, 0.0]
        for renderer in (single, chunked):
            renderer.update_pose(lift, _identity_quats(5, 2))
        expected = single.render(env_origins=origins).rgbd
        assert np.count_nonzero(np.diff(expected[..., 3], axis=0)) > 0, "rows must differ"
        np.testing.assert_array_equal(chunked.render(env_origins=origins).rgbd, expected)

    def test_rebuild_replaces_the_scene_and_resets_bindings(self) -> None:
        renderer = _bound(2, 1, _slab_scene(), _camera())
        lift = np.zeros((2, 1, 3))
        lift[..., 2] = 1.0
        renderer.update_pose(lift, _identity_quats(2, 1))
        renderer.rebuild(_slab_scene())
        with pytest.raises(BackendError, match="bind_cameras"):
            renderer.render()
        renderer.bind_cameras((_camera(),))
        np.testing.assert_allclose(renderer.render().depth, 1.9, atol=1e-9)
        with pytest.raises(ValueError, match="mounts body 'robot'"):
            renderer.bind_cameras((_camera(mount_body="robot"),))
        renderer.rebuild(_robot_scene())
        renderer.bind_cameras((_side_camera(mount_body="robot"),))
        np.testing.assert_allclose(_center(renderer.render().depth[:, 0]), 2.5, atol=1e-9)

    def test_undeclared_features_fail_closed_on_the_fake(self) -> None:
        renderer = FakeBatchRenderer(1, 1, SIZE, SIZE)
        assert not renderer.get_render_capabilities().supports_transparency
        with pytest.raises(UnsupportedCapabilityError, match="transparency"):
            renderer.materialize(_slab_scene(slab_color=(1.0, 0.0, 0.0, 0.5)))
        # The rejected scene did not consume the single materialization.
        renderer.materialize(_slab_scene())
        renderer.bind_cameras((_camera(),))
        np.testing.assert_allclose(renderer.render().depth, 1.9, atol=1e-9)

    def test_contract_defaults_fail_closed_on_every_undeclared_request(self) -> None:
        renderer = _RestrictedRenderer(2, 1)
        capabilities = renderer.get_render_capabilities()
        assert not capabilities.supports_dynamic_bodies and not capabilities.supports_rebuild
        with pytest.raises(UnsupportedCapabilityError, match="dynamic bodies"):
            renderer.materialize(_slab_scene())
        with pytest.raises(UnsupportedCapabilityError, match="meshes"):
            renderer.materialize(_mesh_scene())
        renderer.materialize(_static_scene())
        with pytest.raises(UnsupportedCapabilityError, match="supports_pose_sync"):
            renderer.update_pose(np.zeros((2, 0, 3)), _identity_quats(2, 0))
        with pytest.raises(UnsupportedCapabilityError, match="supports_tensor_pose_sync"):
            renderer.bind_pose_layout(())
        with pytest.raises(UnsupportedCapabilityError, match="tensor rendering"):
            renderer.render_tensor()
        with pytest.raises(UnsupportedCapabilityError, match="supports_rebuild"):
            renderer.rebuild(_static_scene())
        with pytest.raises(UnsupportedCapabilityError, match="per-camera filters"):
            renderer.bind_cameras((_camera(hidden_geom_names=("box",)),))
        renderer.bind_cameras((_camera(),))
        assert renderer.render().rgbd.shape == (2, 1, SIZE, SIZE, 4)

    def test_reference_renderer_needs_no_pose_sync_for_a_static_scene(self) -> None:
        renderer = FakeBatchRenderer(1, 1, SIZE, SIZE)
        renderer.materialize(_static_scene())
        renderer.bind_cameras((_camera(),))
        depth = renderer.render().depth[0, 0]
        np.testing.assert_allclose(depth[1:-1, 1:-1], 1.4, atol=1e-9)
        assert depth[0, 0] == 2.0, "the outer ring sees the ground"
