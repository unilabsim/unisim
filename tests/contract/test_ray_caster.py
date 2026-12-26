"""Contract tests for the backend-neutral ray-query plugin protocol."""

from __future__ import annotations

import dataclasses
import importlib.util

import numpy as np
import pytest

from unisim import (
    BackendError,
    FakeRayCaster,
    GeomType,
    PoseTensorView,
    RayCasterCapabilities,
    RaySceneDescription,
    RayTraceFilter,
    RayTraceOutputs,
    RayTraceTensorResult,
    UnsupportedCapabilityError,
    assert_ray_caster_conformance,
    geom_type,
    require_ray_trace_outputs,
    require_ray_trace_query,
)

DOWN = np.array([[0.0, 0.0, -1.0]])
UP = np.array([[0.0, 0.0, 1.0]])
_TENSOR_REQUIRED = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="tensor runtime requires Torch"
)


def _plane_scene(num_bodies: int = 1) -> RaySceneDescription:
    return RaySceneDescription(
        num_bodies=num_bodies,
        geom_types=(GeomType.PLANE,),
        geom_sizes=np.zeros((1, 3)),
        geom_local_pos=np.zeros((1, 3)),
        geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
        geom_body_ids=np.zeros(1, dtype=np.intp),
    )


def _identity_pose(num_envs: int, num_bodies: int) -> tuple[np.ndarray, np.ndarray]:
    pos = np.zeros((num_envs, num_bodies, 3))
    quat = np.zeros((num_envs, num_bodies, 4))
    quat[..., 0] = 1.0
    return pos, quat


def _trace(caster, origins, directions, max_distance, env_ids=None, **kwargs):
    import torch

    if caster._tensor_layout is None:
        caster.bind_pose_layout(caster._pose_body_names)
    origins = torch.tensor(origins, dtype=torch.float32)
    directions = torch.tensor(directions, dtype=torch.float32)
    if env_ids is not None:
        env_ids = torch.as_tensor(env_ids, dtype=torch.int64)
    return caster.trace_tensor(origins, directions, max_distance, env_ids=env_ids, **kwargs)


def _update_pose(caster, body_pos, body_quat) -> None:
    import torch

    if caster._tensor_layout is None:
        caster.bind_pose_layout(caster._pose_body_names)
    caster.update_pose_tensor(
        PoseTensorView(
            caster._pose_body_names,
            torch.as_tensor(body_pos, dtype=torch.float32),
            torch.as_tensor(body_quat, dtype=torch.float32),
        )
    )


def _materialized_caster(
    num_envs: int = 2, num_rays: int = 2, num_bodies: int = 1
) -> FakeRayCaster:
    caster = FakeRayCaster(num_envs=num_envs, num_rays=num_rays)
    caster.materialize(_plane_scene(num_bodies=num_bodies))
    caster.bind_pose_layout(_plane_scene(num_bodies=num_bodies).body_names)
    return caster


def test_geometry_sync_accepts_deferred_refit_keyword_and_fails_closed() -> None:
    caster = FakeRayCaster()
    with pytest.raises(
        UnsupportedCapabilityError, match="does not support tensor geometry sync"
    ):
        caster.update_geometry_tensor(None, refit=False)  # type: ignore[arg-type]


class TestRaySceneDescription:
    def test_valid_construction_detaches_arrays(self) -> None:
        sizes = np.zeros((1, 3))
        scene = RaySceneDescription(
            num_bodies=1,
            geom_types=("plane",),
            geom_sizes=sizes,
            geom_local_pos=np.zeros((1, 3)),
            geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
            geom_body_ids=np.zeros(1, dtype=np.int64),
        )
        assert scene.num_geoms == 1
        assert scene.geom_types == (GeomType.PLANE,)
        sizes[0, 0] = 1.0
        assert scene.geom_sizes[0, 0] == 0.0
        with pytest.raises(ValueError):
            scene.geom_sizes[0, 0] = 1.0

    def test_rejects_non_integer_num_bodies(self) -> None:
        with pytest.raises(TypeError, match="num_bodies must be an integer"):
            RaySceneDescription(
                num_bodies=True,
                geom_types=(),
                geom_sizes=np.zeros((0, 3)),
                geom_local_pos=np.zeros((0, 3)),
                geom_local_quat=np.zeros((0, 4)),
                geom_body_ids=np.zeros(0, dtype=np.intp),
            )

    def test_rejects_nonpositive_num_bodies(self) -> None:
        with pytest.raises(ValueError, match="num_bodies must be positive"):
            RaySceneDescription(
                num_bodies=0,
                geom_types=(),
                geom_sizes=np.zeros((0, 3)),
                geom_local_pos=np.zeros((0, 3)),
                geom_local_quat=np.zeros((0, 4)),
                geom_body_ids=np.zeros(0, dtype=np.intp),
            )

    def test_rejects_unknown_geom_type(self) -> None:
        with pytest.raises(ValueError, match="unknown ray scene geom type"):
            RaySceneDescription(
                num_bodies=1,
                geom_types=("hffield",),
                geom_sizes=np.zeros((1, 3)),
                geom_local_pos=np.zeros((1, 3)),
                geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
                geom_body_ids=np.zeros(1, dtype=np.intp),
            )

    def test_rejects_hfield_native_code(self) -> None:
        with pytest.raises(ValueError, match="hfield"):
            geom_type(1)

    def test_rejects_wrong_array_shape(self) -> None:
        with pytest.raises(ValueError, match="geom_sizes must have shape"):
            RaySceneDescription(
                num_bodies=1,
                geom_types=("sphere",),
                geom_sizes=np.zeros((2, 3)),
                geom_local_pos=np.zeros((1, 3)),
                geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
                geom_body_ids=np.zeros(1, dtype=np.intp),
            )

    def test_rejects_negative_sizes(self) -> None:
        with pytest.raises(ValueError, match="geom_sizes must be non-negative"):
            RaySceneDescription(
                num_bodies=1,
                geom_types=("sphere",),
                geom_sizes=np.array([[-1.0, 0.0, 0.0]]),
                geom_local_pos=np.zeros((1, 3)),
                geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
                geom_body_ids=np.zeros(1, dtype=np.intp),
            )

    def test_rejects_non_finite_pose(self) -> None:
        with pytest.raises(ValueError, match="geom_local_pos must be finite"):
            RaySceneDescription(
                num_bodies=1,
                geom_types=("sphere",),
                geom_sizes=np.array([[1.0, 0.0, 0.0]]),
                geom_local_pos=np.array([[np.nan, 0.0, 0.0]]),
                geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
                geom_body_ids=np.zeros(1, dtype=np.intp),
            )

    def test_rejects_non_unit_local_quat(self) -> None:
        with pytest.raises(ValueError, match="unit wxyz"):
            RaySceneDescription(
                num_bodies=1,
                geom_types=("sphere",),
                geom_sizes=np.array([[1.0, 0.0, 0.0]]),
                geom_local_pos=np.zeros((1, 3)),
                geom_local_quat=np.array([[2.0, 0.0, 0.0, 0.0]]),
                geom_body_ids=np.zeros(1, dtype=np.intp),
            )

    def test_rejects_out_of_range_body_ids(self) -> None:
        with pytest.raises(ValueError, match="outside"):
            RaySceneDescription(
                num_bodies=1,
                geom_types=("sphere",),
                geom_sizes=np.array([[1.0, 0.0, 0.0]]),
                geom_local_pos=np.zeros((1, 3)),
                geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
                geom_body_ids=np.array([1]),
            )


class TestRayCasterCapabilities:
    def test_defaults_declare_nothing(self) -> None:
        capabilities = RayCasterCapabilities()
        assert not any(dataclasses.asdict(capabilities).values())

    def test_frozen(self) -> None:
        capabilities = RayCasterCapabilities()
        with pytest.raises(dataclasses.FrozenInstanceError):
            capabilities.supports_tensor_rays = True  # type: ignore[misc]

    def test_fake_declares_tensor_primitive_profile(self) -> None:
        capabilities = FakeRayCaster().get_ray_capabilities()
        assert capabilities.supports_per_env_rays
        assert capabilities.supports_device_output
        assert capabilities.supports_tensor_pose_sync
        assert capabilities.supports_tensor_rays
        assert capabilities.torch_devices == ("cpu",)
        assert capabilities.stream_event_ownership == "caller"
        assert capabilities.supports_hit_point
        assert capabilities.supports_tensor_normal
        assert capabilities.supports_geom_id
        assert capabilities.supports_body_id
        assert capabilities.supports_static_filter
        assert capabilities.supports_min_distance


class TestRequireRayTraceOutputs:
    def test_accepts_declared_outputs(self) -> None:
        capabilities = FakeRayCaster().get_ray_capabilities()
        require_ray_trace_outputs(capabilities, RayTraceOutputs(normal=True))


    def test_rejects_undeclared_outputs_fail_closed(self) -> None:
        capabilities = RayCasterCapabilities(supports_hit_point=True)
        with pytest.raises(UnsupportedCapabilityError, match="normal"):
            require_ray_trace_outputs(capabilities, RayTraceOutputs(normal=True))


class TestRequireRayTraceQuery:
    def test_empty_filter_is_an_explicit_noop(self) -> None:
        capabilities = RayCasterCapabilities()
        require_ray_trace_query(capabilities, 0.0, RayTraceFilter())

    def test_nonempty_filter_and_min_distance_fail_closed(self) -> None:
        capabilities = RayCasterCapabilities()
        with pytest.raises(UnsupportedCapabilityError, match="static ray filters"):
            require_ray_trace_query(capabilities, 0.0, RayTraceFilter(allowed_geom_ids=(0,)))
        with pytest.raises(UnsupportedCapabilityError, match="min_distance"):
            require_ray_trace_query(capabilities, 0.1, None)


@_TENSOR_REQUIRED
class TestFakeRayCasterLifecycle:
    def test_trace_before_materialize_fails(self) -> None:
        caster = FakeRayCaster(num_envs=1, num_rays=1)
        with pytest.raises(BackendError, match="materialized"):
            _trace(caster, np.zeros((1, 3)), DOWN, 10.0)

    def test_double_materialize_fails(self) -> None:
        caster = _materialized_caster()
        with pytest.raises(BackendError, match="already materialized"):
            caster.materialize(_plane_scene())

    def test_close_is_idempotent_and_later_queries_fail(self) -> None:
        caster = _materialized_caster()
        caster.close()
        caster.close()
        with pytest.raises(BackendError, match="closed"):
            _trace(caster, np.zeros((2, 3)), DOWN, 10.0)
        with pytest.raises(BackendError, match="closed"):
            caster.materialize(_plane_scene())
        with pytest.raises(BackendError, match="closed"):
            _update_pose(caster, *_identity_pose(2, 1))

    def test_constructor_validates_batch_shape(self) -> None:
        with pytest.raises(TypeError, match="num_envs must be an integer"):
            FakeRayCaster(num_envs=True)
        with pytest.raises(ValueError, match="num_rays must be positive"):
            FakeRayCaster(num_rays=0)

    def test_rejects_non_scene_input(self) -> None:
        caster = FakeRayCaster()
        with pytest.raises(TypeError, match="RaySceneDescription"):
            caster.materialize(object())  # type: ignore[arg-type]


class _NoPerEnvCaster(FakeRayCaster):
    _ray_capabilities = RayCasterCapabilities(
        supports_hit_point=True,
        supports_geom_id=True,
    )


@_TENSOR_REQUIRED
class TestCapabilityBoundaries:
    def test_mesh_geoms_fail_closed(self) -> None:
        caster = FakeRayCaster()
        scene = RaySceneDescription(
            num_bodies=1,
            geom_types=(GeomType.MESH,),
            geom_sizes=np.zeros((1, 3)),
            geom_local_pos=np.zeros((1, 3)),
            geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
            geom_body_ids=np.zeros(1, dtype=np.intp),
        )
        with pytest.raises(UnsupportedCapabilityError, match="mesh"):
            caster.materialize(scene)

    def test_nonpositive_primitive_sizes_fail_closed(self) -> None:
        caster = FakeRayCaster()
        scene = RaySceneDescription(
            num_bodies=1,
            geom_types=(GeomType.SPHERE,),
            geom_sizes=np.zeros((1, 3)),
            geom_local_pos=np.zeros((1, 3)),
            geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
            geom_body_ids=np.zeros(1, dtype=np.intp),
        )
        with pytest.raises(ValueError, match="positive sizes"):
            caster.materialize(scene)


    def test_per_env_rays_rejected_when_undeclared(self) -> None:
        caster = _NoPerEnvCaster(num_envs=2, num_rays=1)
        caster.materialize(_plane_scene())
        caster.bind_pose_layout(_plane_scene().body_names)
        with pytest.raises(UnsupportedCapabilityError, match="per-environment rays"):
            _trace(caster, np.zeros((2, 1, 3)), np.broadcast_to(DOWN, (2, 1, 3)), 10.0)

    def test_undeclared_output_rejected_fail_closed(self) -> None:
        caster = _NoPerEnvCaster(num_envs=1, num_rays=1)
        caster.materialize(_plane_scene())
        caster.bind_pose_layout(_plane_scene().body_names)
        with pytest.raises(UnsupportedCapabilityError, match="normal"):
            _trace(caster, np.zeros((1, 3)), DOWN, 10.0, outputs=RayTraceOutputs(normal=True))
        result = _trace(caster,
            np.zeros((1, 3)),
            DOWN,
            10.0,
            outputs=RayTraceOutputs(hit_point=True, geom_id=True),
        )
        assert result.hit_point is not None
        assert result.geom_id is not None
        assert result.normal is None


@_TENSOR_REQUIRED
class TestFakeRayCasterTrace:
    def test_plane_hit_and_miss_semantics(self) -> None:
        caster = _materialized_caster(num_envs=2, num_rays=2)
        origins = np.array([[0.0, 0.0, 3.0], [0.0, 0.0, 3.0]])
        directions = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])
        result = _trace(caster, origins, directions, 10.0)
        assert result.hit.shape == (2, 2)
        np.testing.assert_array_equal(result.hit, [[True, False], [True, False]])
        np.testing.assert_allclose(result.distance, [[3.0, 10.0], [3.0, 10.0]])

    def test_max_distance_clips_hits(self) -> None:
        caster = _materialized_caster(num_envs=1, num_rays=1)
        result = _trace(caster, np.array([[0.0, 0.0, 3.0]]), DOWN, 2.0)
        assert not result.hit[0, 0]
        assert result.distance[0, 0] == 2.0

    @pytest.mark.parametrize(
        ("geom_type", "size", "local_pos", "expected"),
        [
            ("sphere", (0.5, 0.0, 0.0), (0.0, 0.0, 0.0), 4.5),
            ("box", (0.5, 0.5, 0.5), (0.0, 0.0, 0.0), 4.5),
            ("cylinder", (0.5, 1.0, 0.0), (0.0, 0.0, 0.0), 4.0),
            ("capsule", (0.5, 1.0, 0.0), (0.0, 0.0, 0.0), 3.5),
            ("ellipsoid", (1.0, 0.5, 0.25), (0.0, 0.0, 0.0), 4.75),
        ],
    )
    def test_primitive_intersection_distances(
        self,
        geom_type: str,
        size: tuple[float, float, float],
        local_pos: tuple[float, float, float],
        expected: float,
    ) -> None:
        caster = FakeRayCaster(num_envs=1, num_rays=1)
        caster.materialize(
            RaySceneDescription(
                num_bodies=1,
                geom_types=(geom_type,),
                geom_sizes=np.array([size]),
                geom_local_pos=np.array([local_pos]),
                geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
                geom_body_ids=np.zeros(1, dtype=np.intp),
            )
        )
        result = _trace(caster, np.array([[0.0, 0.0, 5.0]]), DOWN, 100.0)
        assert result.hit[0, 0]
        np.testing.assert_allclose(result.distance[0, 0], expected, rtol=1e-9)

    def test_optional_outputs_are_consistent(self) -> None:
        caster = FakeRayCaster(num_envs=1, num_rays=1)
        caster.materialize(
            RaySceneDescription(
                num_bodies=2,
                geom_types=("sphere",),
                geom_sizes=np.array([[0.5, 0.0, 0.0]]),
                geom_local_pos=np.zeros((1, 3)),
                geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
                geom_body_ids=np.array([1]),
            )
        )
        result = _trace(caster,
            np.array([[0.0, 0.0, 5.0]]),
            DOWN,
            100.0,
            outputs=RayTraceOutputs(hit_point=True, normal=True, geom_id=True, body_id=True),
        )
        np.testing.assert_allclose(result.hit_point[0, 0], [0.0, 0.0, 0.5])
        np.testing.assert_allclose(result.normal[0, 0], [0.0, 0.0, 1.0])
        assert result.geom_id[0, 0] == 0
        assert result.body_id[0, 0] == 1

    def test_missed_rays_report_negative_ids(self) -> None:
        caster = _materialized_caster(num_envs=1, num_rays=1)
        result = _trace(caster,
            np.array([[0.0, 0.0, 1.0]]),
            UP,
            10.0,
            outputs=RayTraceOutputs(geom_id=True, body_id=True),
        )
        assert result.geom_id[0, 0] == -1
        assert result.body_id[0, 0] == -1

    def test_update_pose_moves_geometry_per_environment(self) -> None:
        caster = FakeRayCaster(num_envs=2, num_rays=1)
        caster.materialize(
            RaySceneDescription(
                num_bodies=2,
                geom_types=("plane", "sphere"),
                geom_sizes=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
                geom_local_pos=np.zeros((2, 3)),
                geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
                geom_body_ids=np.array([0, 1]),
            )
        )
        pos, quat = _identity_pose(2, 2)
        pos[:, 1, 2] = [0.0, 2.0]
        _update_pose(caster, pos, quat)
        origins = np.zeros((2, 1, 3))
        origins[..., 2] = 5.0
        directions = np.zeros((2, 1, 3))
        directions[..., 2] = -1.0
        result = _trace(caster, origins, directions, 100.0)
        np.testing.assert_allclose(result.distance[:, 0], [4.5, 2.5])

    def test_selected_rows_limit_the_result_batch(self) -> None:
        caster = _materialized_caster(num_envs=4, num_rays=2)
        origins = np.zeros((2, 2, 3))
        origins[..., 2] = 1.0
        directions = np.broadcast_to(DOWN, (2, 2, 3))
        result = _trace(caster, origins, directions, 10.0, env_ids=[3, 1])
        assert result.distance.shape == (2, 2)
        assert result.hit.all()

    def test_shared_rays_broadcast_over_all_rows(self) -> None:
        caster = _materialized_caster(num_envs=3, num_rays=2)
        origins = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]])
        result = _trace(caster, origins, np.broadcast_to(DOWN, (2, 3)), 10.0)
        np.testing.assert_allclose(result.distance, [[1.0, 2.0]] * 3)

    def test_empty_scene_reports_all_misses(self) -> None:
        caster = FakeRayCaster(num_envs=2, num_rays=1)
        caster.materialize(
            RaySceneDescription(
                num_bodies=1,
                geom_types=(),
                geom_sizes=np.zeros((0, 3)),
                geom_local_pos=np.zeros((0, 3)),
                geom_local_quat=np.zeros((0, 4)),
                geom_body_ids=np.zeros(0, dtype=np.intp),
            )
        )
        result = _trace(caster, np.zeros((2, 1, 3)), np.broadcast_to(DOWN, (2, 1, 3)), 7.0)
        assert not result.hit.any()
        np.testing.assert_allclose(result.distance, 7.0)

    @pytest.mark.parametrize(
        ("origins", "directions", "match"),
        [
            (np.zeros((2, 3)), np.zeros((3, 3)), "one of shapes"),
            (np.zeros((4, 3)), np.zeros((4, 3)), "one of shapes"),
            (np.array([[0.0, 0.0, np.nan]]), DOWN, "must be finite"),
            (np.zeros((1, 3)), np.array([[0.0, 0.0, -2.0]]), "unit vectors"),
        ],
    )
    def test_ray_batch_validation(
        self, origins: np.ndarray, directions: np.ndarray, match: str
    ) -> None:
        caster = _materialized_caster(num_envs=2, num_rays=1)
        with pytest.raises(ValueError, match=match):
            _trace(caster, origins, directions, 10.0)

    def test_max_distance_validation(self) -> None:
        caster = _materialized_caster(num_envs=1, num_rays=1)
        for bad in (0.0, -1.0, np.inf, np.nan):
            with pytest.raises(ValueError, match="max_distance"):
                _trace(caster, np.zeros((1, 3)), DOWN, bad)

    def test_env_ids_validation(self) -> None:
        caster = _materialized_caster(num_envs=2, num_rays=1)
        with pytest.raises(ValueError, match="environment IDs"):
            _trace(caster, np.zeros((1, 3)), DOWN, 10.0, env_ids=[2])
        with pytest.raises(ValueError, match="environment IDs"):
            _trace(caster,
                np.zeros((2, 1, 3)),
                np.broadcast_to(DOWN, (2, 1, 3)),
                10.0,
                env_ids=[1, 1],
            )

    def test_update_pose_validation(self) -> None:
        caster = _materialized_caster(num_envs=2, num_rays=1)
        pos, quat = _identity_pose(2, 1)
        with pytest.raises(ValueError, match="pos_w must have shape"):
            _update_pose(caster, np.zeros((3, 1, 3)), quat)
        with pytest.raises(ValueError, match="quat_w must have shape"):
            _update_pose(caster, pos, np.zeros((3, 1, 4)))

    def test_static_filter_returns_nearest_valid_hit_behind_rejected_geom(self) -> None:
        scene = RaySceneDescription(
            num_bodies=2,
            geom_types=("sphere", "sphere"),
            geom_sizes=np.full((2, 3), 0.5),
            geom_local_pos=np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 1.0]]),
            geom_local_quat=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (2, 1)),
            geom_body_ids=np.array([0, 1], dtype=np.intp),
            body_names=("near", "far"),
        )
        caster = FakeRayCaster(num_envs=1, num_rays=1)
        caster.materialize(scene)
        origin = np.array([[[0.0, 0.0, 3.0]]])
        direction = np.array([[[0.0, 0.0, -1.0]]])
        unfiltered = _trace(caster, origin, direction, 5.0, outputs=RayTraceOutputs(geom_id=True))
        unfiltered_distance = unfiltered.distance.item()
        unfiltered_geom_id = unfiltered.geom_id.item()
        filtered = _trace(caster,
            origin,
            direction,
            5.0,
            outputs=RayTraceOutputs(geom_id=True),
            ray_filter=RayTraceFilter(allowed_geom_ids=(1,)),
        )
        assert unfiltered_distance == pytest.approx(0.5)
        assert unfiltered_geom_id == 0
        assert filtered.hit.item()
        assert filtered.distance.item() == pytest.approx(1.5)
        assert filtered.geom_id.item() == 1
        caster.close()


torch = pytest.importorskip("torch", reason="Torch is required for the ray tensor contract")


@_TENSOR_REQUIRED
class TestFakeRayTensorProfile:
    def _tensor_caster(self, num_envs: int = 2, num_rays: int = 2) -> FakeRayCaster:
        return _materialized_caster(num_envs=num_envs, num_rays=num_rays)

    def _pose(self, num_envs: int) -> PoseTensorView:
        pos = torch.zeros((num_envs, 1, 3), dtype=torch.float32)
        quat = torch.zeros((num_envs, 1, 4), dtype=torch.float32)
        quat[..., 0] = 1.0
        return PoseTensorView(body_names=("body_0",), pos_w=pos, quat_w=quat)

    def test_tensor_trace_parity_and_persistent_views(self) -> None:
        caster = self._tensor_caster()
        caster.update_pose_tensor(self._pose(2))
        origins = torch.zeros((2, 3), dtype=torch.float32)
        origins[:, 2] = 2.0
        directions = torch.zeros_like(origins)
        directions[:, 2] = -1.0
        outputs = RayTraceOutputs(hit_point=True, normal=True, geom_id=True, body_id=True)
        tensor_result = caster.trace_tensor(origins, directions, 3.0, outputs=outputs)
        host_result = _trace(caster, origins.numpy(), directions.numpy(), 3.0, outputs=outputs)
        assert isinstance(tensor_result, RayTraceTensorResult)
        torch.testing.assert_close(
            tensor_result.distance, torch.as_tensor(host_result.distance, dtype=torch.float32)
        )
        torch.testing.assert_close(
            tensor_result.hit, torch.as_tensor(host_result.hit, dtype=torch.bool)
        )
        torch.testing.assert_close(
            tensor_result.hit_point, torch.as_tensor(host_result.hit_point, dtype=torch.float32)
        )
        torch.testing.assert_close(
            tensor_result.normal, torch.as_tensor(host_result.normal, dtype=torch.float32)
        )
        torch.testing.assert_close(
            tensor_result.geom_id, torch.as_tensor(host_result.geom_id, dtype=torch.int32)
        )
        torch.testing.assert_close(
            tensor_result.body_id, torch.as_tensor(host_result.body_id, dtype=torch.int32)
        )

        selected_rows = torch.tensor([1], dtype=torch.int64)
        selected_origins = origins[1:].repeat(1, 2, 1)
        selected_directions = directions[1:].repeat(1, 2, 1)
        selected = caster.trace_tensor(
            selected_origins, selected_directions, 2.0, env_ids=selected_rows
        )
        first = selected.distance
        again = caster.trace_tensor(
            selected_origins, selected_directions, 1.0, env_ids=selected_rows
        )
        assert first is again.distance
        torch.testing.assert_close(again.distance, torch.full((1, 2), 1.0))

    def test_close_releases_tensor_pose_aliases_and_result_cache(self) -> None:
        caster = self._tensor_caster()
        caster.update_pose_tensor(self._pose(2))
        origins = torch.zeros((2, 3), dtype=torch.float32)
        origins[:, 2] = 2.0
        directions = torch.zeros_like(origins)
        directions[:, 2] = -1.0
        caster.trace_tensor(origins, directions, 3.0)

        caster.close()

        assert caster._tensor_pos is None
        assert caster._tensor_quat is None
        assert caster._tensor_layout is None
        assert caster._tensor_results == {}

    def test_tensor_rich_query_parity(self) -> None:
        caster = self._tensor_caster()
        origins = torch.zeros((2, 3), dtype=torch.float32)
        origins[:, 2] = 2.0
        directions = torch.zeros_like(origins)
        directions[:, 2] = -1.0
        ray_filter = RayTraceFilter(allowed_geom_ids=(0,))
        tensor_result = caster.trace_tensor(
            origins,
            directions,
            3.0,
            min_distance=1.0,
            ray_filter=ray_filter,
        )
        host_result = _trace(caster,
            origins.numpy(),
            directions.numpy(),
            3.0,
            min_distance=1.0,
            ray_filter=ray_filter,
        )
        torch.testing.assert_close(
            tensor_result.distance, torch.as_tensor(host_result.distance, dtype=torch.float32)
        )
        rejected = caster.trace_tensor(origins, directions, 3.0, min_distance=2.5)
        assert not rejected.hit.any()
        torch.testing.assert_close(rejected.distance, torch.full((2, 2), 3.0))

    def test_tensor_pose_accepts_packed_strided_packet_views(self) -> None:
        caster = self._tensor_caster()
        packet = torch.zeros((2, 10), dtype=torch.float32)
        packet[:, 0:3] = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.1, 1.0]], dtype=torch.float32)
        packet[:, 4:8] = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32
        )
        packed_pose = PoseTensorView(
            body_names=("body_0",),
            pos_w=packet[:, 0:3].reshape(2, 1, 3),
            quat_w=packet[:, 4:8].reshape(2, 1, 4),
        )
        assert not packed_pose.pos_w.is_contiguous()
        assert not packed_pose.quat_w.is_contiguous()
        caster.update_pose_tensor(packed_pose)
        assert caster._tensor_pos.data_ptr() == packed_pose.pos_w.data_ptr()
        assert caster._tensor_quat.data_ptr() == packed_pose.quat_w.data_ptr()

        origins = torch.zeros((2, 3), dtype=torch.float32)
        origins[:, 2] = 2.0
        directions = torch.zeros_like(origins)
        directions[:, 2] = -1.0
        result = caster.trace_tensor(origins, directions, 3.0)
        torch.testing.assert_close(result.distance, torch.full((2, 2), 1.0))

    def test_tensor_pose_rejects_unsafe_storage_without_hidden_copy(self) -> None:
        caster = _materialized_caster(num_envs=2, num_rays=1, num_bodies=2)
        original_pose = self._two_body_pose()
        caster.update_pose_tensor(original_pose)
        original = caster._tensor_pos
        contiguous_calls = 0
        original_contiguous = torch.Tensor.contiguous

        def reject_contiguous(self: torch.Tensor, *args: object, **kwargs: object):
            nonlocal contiguous_calls
            contiguous_calls += 1
            raise AssertionError("pose validation silently materialized storage")

        values = torch.zeros((2, 2, 3), dtype=torch.float32)
        invalid_cases = (
            ("overlapping", values.as_strided((2, 2, 3), (3, 2, 1))),
            ("innermost stride", values[:, :1, :].permute(1, 0, 2).expand(2, 2, 3)),
        )
        torch.Tensor.contiguous = reject_contiguous  # type: ignore[method-assign]
        try:
            for label, pos in invalid_cases:
                with pytest.raises(ValueError, match=label):
                    caster.update_pose_tensor(
                        PoseTensorView(
                            body_names=("body_0", "body_1"),
                            pos_w=pos,
                            quat_w=original_pose.quat_w,
                        )
                    )
        finally:
            torch.Tensor.contiguous = original_contiguous  # type: ignore[method-assign]
        assert contiguous_calls == 0
        assert caster._tensor_pos is original

    def _two_body_pose(self) -> PoseTensorView:
        pos = torch.zeros((2, 2, 3), dtype=torch.float32)
        quat = torch.zeros((2, 2, 4), dtype=torch.float32)
        quat[..., 0] = 1.0
        return PoseTensorView(body_names=("body_0", "body_1"), pos_w=pos, quat_w=quat)

    def test_tensor_layout_and_input_validation_fail_closed(self) -> None:
        caster = self._tensor_caster()
        with pytest.raises(BackendError, match="already bound"):
            caster.bind_pose_layout(("body_0",))
        with pytest.raises(ValueError, match="must equal the scene body layout"):
            fresh = FakeRayCaster(num_envs=2, num_rays=1)
            fresh.materialize(_plane_scene())
            fresh.bind_pose_layout(("body_0", "extra"))

        with pytest.raises(ValueError, match="does not match bound layout"):
            caster.update_pose_tensor(
                PoseTensorView(
                    body_names=("other",),
                    pos_w=torch.zeros((2, 1, 3)),
                    quat_w=torch.zeros((2, 1, 4)),
                )
            )
        with pytest.raises(TypeError, match="float32"):
            pose = self._pose(2)
            caster.update_pose_tensor(
                PoseTensorView(
                    body_names=pose.body_names,
                    pos_w=pose.pos_w.double(),
                    quat_w=pose.quat_w,
                )
            )

        origins = torch.zeros((2, 3), dtype=torch.float32)
        directions = torch.zeros_like(origins)
        directions[:, 2] = -1.0
        with pytest.raises(ValueError, match="contiguous"):
            caster.trace_tensor(origins.t(), directions.t(), 2.0)
        with pytest.raises(TypeError, match="int64"):
            caster.trace_tensor(
                origins, directions, 2.0, env_ids=torch.tensor([0], dtype=torch.int32)
            )

    def test_tensor_normal_capability_fails_closed_when_undeclared(self) -> None:
        class _NoTensorNormalCaster(FakeRayCaster):
            _ray_capabilities = RayCasterCapabilities(
                supports_per_env_rays=True,
                supports_device_output=True,
                supports_tensor_pose_sync=True,
                supports_tensor_rays=True,
                torch_devices=("cpu",),
                stream_event_ownership="caller",
                supports_hit_point=True,
                supports_geom_id=True,
                supports_body_id=True,
            )

        caster = _NoTensorNormalCaster(num_envs=2, num_rays=2)
        caster.materialize(_plane_scene())
        caster.bind_pose_layout(("body_0",))
        origins = torch.zeros((2, 3), dtype=torch.float32)
        directions = torch.zeros_like(origins)
        directions[:, 2] = -1.0
        with pytest.raises(UnsupportedCapabilityError, match="normal"):
            caster.trace_tensor(origins, directions, 2.0, outputs=RayTraceOutputs(normal=True))

    def test_tensor_path_requires_bound_layout_and_rejects_cuda(self) -> None:
        caster = FakeRayCaster(num_envs=2, num_rays=2)
        caster.materialize(_plane_scene())
        origins = torch.zeros((2, 3), dtype=torch.float32)
        directions = torch.as_tensor(np.broadcast_to(DOWN, (2, 3)), dtype=torch.float32)
        with pytest.raises(BackendError, match="bind_pose_layout"):
            caster.trace_tensor(origins, directions, 2.0)
        caster.bind_pose_layout(("body_0",))
        pose = self._pose(2)
        if torch.cuda.is_available():
            cuda_pose = PoseTensorView(
                body_names=pose.body_names,
                pos_w=pose.pos_w.cuda(),
                quat_w=pose.quat_w.cuda(),
            )
            with pytest.raises(ValueError, match="cpu"):
                caster.update_pose_tensor(cuda_pose)


class TestRayTensorCapabilityValidation:
    def test_tensor_capabilities_require_complete_profile(self) -> None:
        with pytest.raises(ValueError, match="supports_device_output requires"):
            RayCasterCapabilities(supports_device_output=True)
        with pytest.raises(ValueError, match="supports_tensor_rays requires"):
            RayCasterCapabilities(
                supports_per_env_rays=False,
                supports_tensor_rays=True,
            )
        with pytest.raises(ValueError, match="torch_devices"):
            RayCasterCapabilities(
                supports_per_env_rays=True,
                supports_tensor_pose_sync=True,
                supports_tensor_rays=True,
                supports_device_output=True,
            )
        with pytest.raises(ValueError, match="caller"):
            RayCasterCapabilities(
                supports_per_env_rays=True,
                supports_tensor_pose_sync=True,
                supports_tensor_rays=True,
                supports_device_output=True,
                torch_devices=("cpu",),
                stream_event_ownership="caster",
            )
        with pytest.raises(ValueError, match="supports_tensor_normal requires"):
            RayCasterCapabilities(supports_tensor_normal=True)

    def test_min_distance_must_be_strictly_less_than_max_distance(self) -> None:
        caster = _materialized_caster()
        origins = np.zeros((1, 3))
        directions = np.zeros((1, 3))
        directions[:, 2] = -1.0
        with pytest.raises(ValueError, match="less than max_distance"):
            _trace(caster, origins, directions, max_distance=1.0, min_distance=1.0)
        with pytest.raises(ValueError, match="less than max_distance"):
            _trace(caster, origins, directions, max_distance=1.0, min_distance=2.0)
        caster.close()

    def test_rejects_invalid_torch_device_declaration(self) -> None:
        with pytest.raises(ValueError, match="invalid ray caster Torch device"):
            RayCasterCapabilities(
                supports_per_env_rays=True,
                supports_tensor_pose_sync=True,
                supports_tensor_rays=True,
                supports_device_output=True,
                torch_devices=("gpu",),
                stream_event_ownership="caller",
            )


@_TENSOR_REQUIRED
class TestRayCasterConformance:
    def test_conformance_accepts_fake_caster(self) -> None:
        assert_ray_caster_conformance(FakeRayCaster(num_envs=2, num_rays=3))
