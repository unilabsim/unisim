"""Reusable checks for adapter authors.

The helper intentionally tests only the public contract. Engine-specific
fixtures and expensive differential tests belong to adapter-owned suites.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from os import PathLike
from typing import Any

import numpy as np

from .backend.base import SimBackend, TensorExecution
from .backend.floating_root_servo import FloatingRootServoConfig, FloatingRootServoGainRandomization
from .capabilities.declarations import CapabilityReport, SupportLevel
from .dr.types import RESET_TERM_SPECS, TensorResetRandomizationPayload
from .errors import BackendCapability, BackendError, UnsupportedCapabilityError
from .perception.batch_render import (
    BatchRenderer,
    CameraSpec,
    RenderSceneDescription,
    RenderTensorResult,
)
from .perception.contract_scene import CONTRACT_QPOS, contract_pose
from .perception.descriptors import GeomType, MeshDescription, PoseTensorView
from .perception.providers import PoseTransfer, require_perception_support
from .perception.ray_query import (
    RayCaster,
    RaySceneDescription,
    RayTraceFilter,
    RayTraceOutputs,
)
from .perception.stack import PerceptionStack, RayCasterFactory, RendererFactory

_RESET_DELTA_TERMS = frozenset(spec.name for spec in RESET_TERM_SPECS if spec.is_delta)
_RESET_TERM_TAIL_NDIMS = {spec.name: spec.tail_ndim for spec in RESET_TERM_SPECS}


def assert_deformable_backend_conformance(backend: SimBackend) -> None:
    """Exercise nodal ordering, selected state commits, and reset on a fresh scene."""
    report = backend.get_capabilities()
    names = backend.get_deformable_names()
    assert names and len(set(names)) == len(names)
    assert report.get("deformable.state.tensor").support in (
        SupportLevel.EXACT,
        SupportLevel.APPROXIMATE,
    )
    _check_nodal_publication(backend, names, report)


def _check_nodal_publication(
    backend: SimBackend, names: tuple[str, ...], report: CapabilityReport
) -> None:
    """Keep the original bindings alive across writes, integration and reset."""
    import torch

    from .backend.deformable import summarize_deformable_views

    inventory = {item.name: item.width for item in backend.get_sensor_inventory()}
    fields = {name: backend.get_deformable_views(name) for name in names}
    summaries = {name: backend.get_sensor_view(f"deformable:{name}") for name in names}
    vertices = {
        (name, i): backend.get_sensor_view(f"vertex:{name}:{i}")
        for name, views in fields.items()
        for i in {0, views["positions"].shape[1] - 1}
    }

    def check_views() -> None:
        for name, views in fields.items():
            current = backend.get_deformable_views(name)
            pos = views["positions"]
            assert pos.ndim == 3 and pos.shape[0] == backend.num_envs
            assert pos.shape[1] > 0 and pos.shape[2] == 3
            for key in ("positions", "velocities"):
                view = views[key]
                assert view.shape == pos.shape and view.dtype == torch.float32
                assert view.device == pos.device and torch.isfinite(view).all()
                assert view.data_ptr() == current[key].data_ptr()
            summary = f"deformable:{name}"
            assert inventory[summary] == 12
            assert summaries[name].data_ptr() == backend.get_sensor_view(summary).data_ptr()
            torch.testing.assert_close(summaries[name], summarize_deformable_views(views))
        for (name, i), vertex in vertices.items():
            assert inventory[f"vertex:{name}:{i}"] == 3
            torch.testing.assert_close(vertex, fields[name]["positions"][:, i])

    check_views()
    stepping = backend.get_tensor_capabilities().stepping
    assert (report.get("tensor.stepping").support == SupportLevel.EXACT) == stepping
    device = fields[names[0]]["positions"].device
    rows = torch.tensor([backend.num_envs - 1], device=device)
    independent = report.get("deformable.reset.independent").support == SupportLevel.EXACT
    if independent:
        backend.reset_deformables_tensor()
        check_views()
    rest = {name: views["positions"][-1:].clone() for name, views in fields.items()}
    writable = report.get("deformable.state.write_tensor").support == SupportLevel.EXACT
    if writable:
        for name, views in fields.items():
            other = {key: value[:-1].clone() for key, value in views.items()}
            pos = rest[name].contiguous().clone()
            pos[..., 2] += 0.001
            vel = torch.full_like(pos, 0.025)
            backend.set_deformable_state_tensor(name, rows, pos, vel)
            for key, expected in (("positions", pos), ("velocities", vel)):
                torch.testing.assert_close(views[key][-1:], expected, atol=1e-5, rtol=1e-5)
                assert torch.equal(views[key][:-1], other[key])
            check_views()
    if stepping:
        ctrl = torch.zeros((backend.num_envs, backend.num_actuators), device=device)
        result = backend.step_tensor(ctrl)
        if result is not None and "simulation_error" in result:
            assert not result["simulation_error"].any()
        check_views()
    if independent:
        untouched = {
            (name, key): value[:-1].clone()
            for name, views in fields.items()
            for key, value in views.items()
        }
        backend.reset_deformables_tensor(rows)
        check_views()
        for name, views in fields.items():
            torch.testing.assert_close(views["positions"][-1:], rest[name])
            assert not torch.count_nonzero(views["velocities"][-1:])
            for key, value in views.items():
                assert torch.equal(value[:-1], untouched[name, key])
        backend.reset_deformables_tensor()
        check_views()


def assert_ray_caster_conformance(caster: RayCaster) -> None:
    """Run cheap lifecycle and geometry checks against a fresh tensor-only caster."""
    capabilities = caster.get_ray_capabilities()
    assert capabilities.supports_tensor_rays and capabilities.supports_device_output
    assert caster.num_envs > 0 and caster.num_rays > 0
    scene = RaySceneDescription(
        num_bodies=1,
        geom_types=(GeomType.PLANE,),
        geom_sizes=np.zeros((1, 3), dtype=np.float64),
        geom_local_pos=np.zeros((1, 3), dtype=np.float64),
        geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
        geom_body_ids=np.zeros(1, dtype=np.intp),
    )
    down_origin = np.zeros((caster.num_rays, 3), dtype=np.float64)
    down_origin[:, 2] = 1.0
    down_direction = np.tile(np.array([0.0, 0.0, -1.0]), (caster.num_rays, 1))

    def expect_raises(error_type: type[Exception], fn) -> None:
        try:
            fn()
        except error_type:
            return
        raise AssertionError(f"expected {error_type.__name__}")

    expect_raises(
        BackendError,
        lambda: caster.trace_tensor(down_origin, down_direction, 10.0),
    )
    caster.materialize(scene)
    expect_raises(BackendError, lambda: caster.materialize(scene))

    try:
        import torch
    except ImportError as error:
        raise AssertionError("tensor-only ray caster conformance requires Torch") from error

    candidates = []
    if "cpu" in capabilities.torch_devices:
        candidates.append(torch.device("cpu"))
    supports_cuda = any(label.startswith("cuda") for label in capabilities.torch_devices)
    if supports_cuda and torch.cuda.is_available():
        candidates.append(torch.device("cuda", index=torch.cuda.current_device()))
    assert candidates, f"no declared tensor device is available: {capabilities.torch_devices}"
    device = None
    caster.bind_pose_layout(tuple(scene.body_names))
    for candidate in candidates:
        pose = PoseTensorView(
            body_names=tuple(scene.body_names),
            pos_w=torch.zeros(
                (caster.num_envs, scene.num_bodies, 3), dtype=torch.float32, device=candidate
            ),
            quat_w=torch.zeros(
                (caster.num_envs, scene.num_bodies, 4), dtype=torch.float32, device=candidate
            ),
        )
        pose.quat_w[..., 0] = 1.0
        try:
            caster.update_pose_tensor(pose)
        except ValueError:
            continue
        device = candidate
        break
    assert device is not None, "the caster rejected every declared tensor device"

    def trace(origins, directions, limit, **kwargs):
        origins = torch.as_tensor(origins, dtype=torch.float32, device=device)
        directions = torch.as_tensor(directions, dtype=torch.float32, device=device)
        if "env_ids" in kwargs and kwargs["env_ids"] is not None:
            kwargs["env_ids"] = torch.as_tensor(kwargs["env_ids"], dtype=torch.int64, device=device)
        return caster.trace_tensor(origins, directions, limit, **kwargs)

    result = trace(down_origin, down_direction, 10.0)
    assert result.distance.shape == (caster.num_envs, caster.num_rays)
    assert result.hit.shape == (caster.num_envs, caster.num_rays)
    assert result.hit.all(), "downward rays must hit the ground plane"
    np.testing.assert_allclose(result.distance.cpu().numpy(), 1.0, rtol=1e-6, atol=1e-9)

    miss = trace(down_origin, -down_direction, 10.0)
    assert not miss.hit.any(), "upward rays must miss the ground plane"
    np.testing.assert_allclose(miss.distance.cpu().numpy(), 10.0)

    if capabilities.supports_min_distance:
        inclusive = trace(
            down_origin + np.array([0.0, 0.0, 1.0]),
            down_direction,
            10.0,
            min_distance=2.0,
        )
        assert inclusive.hit.all()
        np.testing.assert_allclose(inclusive.distance.cpu().numpy(), 2.0, rtol=1e-6, atol=1e-9)
        rejected = trace(down_origin, down_direction, 10.0, min_distance=1.5)
        assert not rejected.hit.any()
        np.testing.assert_allclose(rejected.distance.cpu().numpy(), 10.0)
    else:
        expect_raises(
            UnsupportedCapabilityError,
            lambda: trace(down_origin, down_direction, 10.0, min_distance=1.5),
        )

    if capabilities.supports_static_filter:
        allowed = trace(
            down_origin, down_direction, 10.0, ray_filter=RayTraceFilter(allowed_geom_ids=(0,))
        )
        assert allowed.hit.all()
        excluded = trace(
            down_origin,
            down_direction,
            10.0,
            ray_filter=RayTraceFilter(excluded_body_ids=(0,)),
        )
        assert not excluded.hit.any()
        np.testing.assert_allclose(excluded.distance.cpu().numpy(), 10.0)
    else:
        expect_raises(
            UnsupportedCapabilityError,
            lambda: trace(
                down_origin,
                down_direction,
                10.0,
                ray_filter=RayTraceFilter(allowed_geom_ids=(0,)),
            ),
        )

    selected = trace(down_origin, down_direction, 10.0, env_ids=np.arange(1))
    assert selected.distance.shape == (1, caster.num_rays)
    if capabilities.supports_per_env_rays:
        per_env = trace(
            np.broadcast_to(down_origin, (caster.num_envs, caster.num_rays, 3)),
            np.broadcast_to(down_direction, (caster.num_envs, caster.num_rays, 3)),
            10.0,
        )
        np.testing.assert_allclose(per_env.distance.cpu().numpy(), result.distance.cpu().numpy())
    else:
        expect_raises(
            UnsupportedCapabilityError,
            lambda: trace(
                np.broadcast_to(down_origin, (caster.num_envs, caster.num_rays, 3)),
                np.broadcast_to(down_direction, (caster.num_envs, caster.num_rays, 3)),
                10.0,
            ),
        )

    declared = (
        ("hit_point", capabilities.supports_hit_point),
        ("normal", capabilities.supports_tensor_normal),
        ("geom_id", capabilities.supports_geom_id),
        ("body_id", capabilities.supports_body_id),
    )
    requested = RayTraceOutputs(**{name: flag for name, flag in declared})
    full = trace(down_origin, down_direction, 10.0, outputs=requested)
    for name, flag in declared:
        assert (getattr(full, name) is not None) == flag, name
    if not all(flag for _, flag in declared):
        undeclared = next(name for name, flag in declared if not flag)
        expect_raises(
            UnsupportedCapabilityError,
            lambda: trace(
                down_origin,
                down_direction,
                10.0,
                outputs=RayTraceOutputs(**{undeclared: True}),
            ),
        )
    if capabilities.supports_tensor_normal:
        assert full.normal is not None
        np.testing.assert_allclose(
            full.normal.cpu().numpy(),
            np.broadcast_to(np.array([0.0, 0.0, 1.0]), full.normal.shape),
            atol=1e-6,
        )
    repeated = trace(down_origin, down_direction, 10.0, outputs=requested)
    assert repeated.distance is full.distance
    assert repeated.hit is full.hit

    caster.close()
    caster.close()
    expect_raises(BackendError, lambda: trace(down_origin, down_direction, 10.0))


# The canonical render scene is a wide thin slab, owned by one dynamic body,
# lying over an infinite ground plane. A world-fixed camera hangs two metres
# above the slab center and looks straight down with a 90-degree field of view,
# so every pixel of every resolution sees the same analytic depth.
_CONFORMANCE_SLAB_HALF_EXTENT = 5.0
_CONFORMANCE_SLAB_HALF_HEIGHT = 0.1
_CONFORMANCE_CAMERA_HEIGHT = 2.0
_CONFORMANCE_SLAB_COLOR = (1.0, 0.0, 0.0, 1.0)
_CONFORMANCE_GROUND_COLOR = (0.0, 0.0, 1.0, 1.0)


def _render_conformance_scene(
    slab_color: tuple[float, float, float, float] = _CONFORMANCE_SLAB_COLOR,
) -> RenderSceneDescription:
    return RenderSceneDescription(
        body_names=("slab",),
        geom_types=(GeomType.PLANE, GeomType.BOX),
        geom_sizes=np.array(
            [
                [0.0, 0.0, 0.0],
                [
                    _CONFORMANCE_SLAB_HALF_EXTENT,
                    _CONFORMANCE_SLAB_HALF_EXTENT,
                    _CONFORMANCE_SLAB_HALF_HEIGHT,
                ],
            ]
        ),
        geom_local_pos=np.zeros((2, 3), dtype=np.float64),
        geom_local_quat=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (2, 1)),
        geom_body_ids=np.array([-1, 0], dtype=np.intp),
        geom_colors=np.array([_CONFORMANCE_GROUND_COLOR, slab_color], dtype=np.float32),
        geom_names=("ground", "slab"),
        body_parent_ids=np.array([-1], dtype=np.intp),
    )


def _render_conformance_mesh_scene() -> RenderSceneDescription:
    return RenderSceneDescription(
        body_names=("slab",),
        geom_types=(GeomType.MESH,),
        geom_sizes=np.zeros((1, 3), dtype=np.float64),
        geom_local_pos=np.zeros((1, 3), dtype=np.float64),
        geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
        geom_body_ids=np.array([0], dtype=np.intp),
        geom_colors=np.array([_CONFORMANCE_SLAB_COLOR], dtype=np.float32),
        geom_names=("slab",),
        meshes=(
            MeshDescription(
                "mesh:triangle",
                np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
                np.array([0, 1, 2], dtype=np.int32),
            ),
        ),
        geom_mesh_ids=np.array([0], dtype=np.intp),
        body_parent_ids=np.array([-1], dtype=np.intp),
    )


def assert_batch_renderer_conformance(renderer: BatchRenderer, *, depth_atol: float = 0.02) -> None:
    """Run lifecycle and camera checks against a fresh tensor-only renderer.

    The canonical scene is one infinite ground plane under a wide thin slab
    owned by one dynamic body. The check covers feature negotiation, camera
    binding, row selection, environment origins, clipping, pose updates,
    camera filters, rebuild, persistent outputs, and close. It mutates and
    closes the renderer, so use a dedicated instance.
    """
    _assert_device_only_batch_renderer_conformance(renderer, depth_atol=depth_atol)


def _assert_device_only_batch_renderer_conformance(
    renderer: BatchRenderer, *, depth_atol: float
) -> None:
    """Exercise the complete lifecycle through the device-resident tensor profile."""
    capabilities = renderer.get_render_capabilities()
    missing = tuple(
        name
        for name in (
            "supports_dynamic_bodies",
            "supports_primitives",
            "supports_plane",
            "supports_tensor_pose_sync",
            "supports_tensor_render",
            "supports_device_output",
        )
        if not getattr(capabilities, name)
    )
    assert not missing, f"device-only batch renderer conformance requires {missing}"
    num_envs = renderer.num_envs
    num_cameras = renderer.num_cameras
    shape = (num_envs, num_cameras, renderer.height, renderer.width, 4)
    slab = _render_conformance_scene()
    slab_depth = _CONFORMANCE_CAMERA_HEIGHT - _CONFORMANCE_SLAB_HALF_HEIGHT

    def camera(name: str = "cam", **overrides: Any) -> CameraSpec:
        values: dict[str, Any] = {
            "name": name,
            "width": renderer.width,
            "height": renderer.height,
            "fov_y": 90.0,
            "offset_pos": [0.0, 0.0, _CONFORMANCE_CAMERA_HEIGHT],
            "offset_quat": [1.0, 0.0, 0.0, 0.0],
        }
        values.update(overrides)
        return CameraSpec(**values)

    def camera_set(**overrides: Any) -> tuple[CameraSpec, ...]:
        return tuple(camera(f"cam_{index}", **overrides) for index in range(num_cameras))

    def expect_raises(error_type: type[Exception], fn) -> None:
        try:
            fn()
        except error_type:
            return
        raise AssertionError(f"expected {error_type.__name__}")

    if not capabilities.supports_transparency:
        expect_raises(
            UnsupportedCapabilityError,
            lambda: renderer.materialize(_render_conformance_scene((1.0, 0.0, 0.0, 0.5))),
        )
    if not capabilities.supports_meshes:
        expect_raises(
            UnsupportedCapabilityError,
            lambda: renderer.materialize(_render_conformance_mesh_scene()),
        )
    expect_raises(BackendError, lambda: renderer.render_tensor())
    renderer.materialize(slab)
    expect_raises(BackendError, lambda: renderer.materialize(slab))
    expect_raises(BackendError, lambda: renderer.render_tensor())
    expect_raises(ValueError, lambda: renderer.bind_cameras((*camera_set(), camera("extra"))))
    renderer.bind_pose_layout(slab.body_names)
    renderer.bind_cameras(camera_set())

    try:
        import torch
    except ImportError as error:
        raise AssertionError("device-only batch renderer conformance requires Torch") from error

    candidates = []
    if "cpu" in capabilities.torch_devices:
        candidates.append(torch.device("cpu"))
    supports_cuda = any(label.startswith("cuda") for label in capabilities.torch_devices)
    if supports_cuda and torch.cuda.is_available():
        candidates.append(torch.device("cuda", index=torch.cuda.current_device()))
    assert candidates, f"no declared tensor device is available: {capabilities.torch_devices}"
    device = candidates[0]

    def pose_at(height: float) -> PoseTensorView:
        pos_w = torch.zeros((num_envs, 1, 3), dtype=torch.float32, device=device)
        quat_w = torch.zeros((num_envs, 1, 4), dtype=torch.float32, device=device)
        pos_w[..., 2] = height
        quat_w[..., 0] = 1.0
        return PoseTensorView(body_names=("slab",), pos_w=pos_w, quat_w=quat_w)

    def assert_depth(result: RenderTensorResult, expected: float, atol: float = depth_atol) -> None:
        assert tuple(result.rgbd.shape) == shape
        assert result.rgbd.dtype == torch.float16
        np.testing.assert_allclose(result.depth.float().cpu().numpy()[..., 0], expected, atol=atol)

    renderer.update_pose_tensor(pose_at(0.0))
    result = renderer.render_tensor()
    assert_depth(result, slab_depth)
    assert torch.all(result.rgb[..., 0] > result.rgb[..., 2]), "the slab must be red"
    origins = torch.zeros((num_envs, 3), dtype=torch.float32, device=device)
    origins[:, 0] = 0.5 * torch.arange(num_envs, device=device)
    origins[:, 1] = -0.5
    assert_depth(renderer.render_tensor(origins), slab_depth)
    selected = renderer.render_tensor(origins, torch.arange(1, dtype=torch.int64, device=device))
    assert tuple(selected.rgbd.shape) == (1, num_cameras, renderer.height, renderer.width, 4)
    repeated = renderer.render_tensor(origins)
    assert repeated.rgbd is result.rgbd
    # A fixed camera belongs to its environment frame: lifting the frame lifts
    # the camera with the static ground, which then hides the world-posed slab
    # and stays one camera height below.
    lifted = origins.clone()
    lifted[:, 2] = 1.0
    assert_depth(renderer.render_tensor(lifted), _CONFORMANCE_CAMERA_HEIGHT)

    renderer.bind_cameras(camera_set(far=1.5))
    assert_depth(renderer.render_tensor(origins), 1.5, atol=1e-5)
    renderer.bind_cameras(camera_set())
    renderer.update_pose_tensor(pose_at(1.0))
    assert_depth(renderer.render_tensor(origins), slab_depth - 1.0)
    renderer.update_pose_tensor(pose_at(0.0))

    if capabilities.supports_camera_filter:
        renderer.bind_cameras(camera_set(hidden_body_names=("slab",)))
        assert_depth(renderer.render_tensor(origins), _CONFORMANCE_CAMERA_HEIGHT)
    else:
        expect_raises(
            UnsupportedCapabilityError,
            lambda: renderer.bind_cameras(camera_set(hidden_body_names=("slab",))),
        )
    if capabilities.supports_rebuild:
        renderer.rebuild(slab)
        expect_raises(BackendError, lambda: renderer.render_tensor())
        renderer.bind_pose_layout(slab.body_names)
        renderer.bind_cameras(camera_set())
        renderer.update_pose_tensor(pose_at(0.0))
        assert_depth(renderer.render_tensor(origins), slab_depth)
    else:
        expect_raises(UnsupportedCapabilityError, lambda: renderer.rebuild(slab))
    renderer.close()
    renderer.close()
    expect_raises(BackendError, lambda: renderer.render_tensor())


def assert_floating_root_servo_conformance(backend: SimBackend, body_name: str) -> None:
    """Exercise declaration, persistent writes, stepping, and selected reset.

    The named body must be a free root or a canonical three-slide-plus-ball
    root. This check mutates the backend and therefore runs on a dedicated
    fixture, not a scene shared with numerical acceptance tests.
    """
    supported = backend.get_tensor_capabilities().floating_root_servo
    config = FloatingRootServoConfig(
        body_name,
        reset_randomization=FloatingRootServoGainRandomization(
            kp_t=(1.0, 1.0), kd_t=(1.0, 1.0), kp_r=(1.0, 1.0), kd_r=(1.0, 1.0)
        ),
    )
    if not supported:
        try:
            backend.configure_floating_root_servo(config)
        except NotImplementedError:
            return
        raise AssertionError("an undeclared backend accepted a floating-root servo")
    backend.configure_floating_root_servo(config)
    backend.set_floating_root_servo_target(body_name, [0, 0, 0, 1, 0, 0, 0])
    backend.set_floating_root_servo_gains(body_name, kp_t=0, kd_t=0, kp_r=0, kd_r=0)
    try:
        import torch
    except ImportError:
        return
    capabilities = backend.get_tensor_capabilities()
    if "cpu" in capabilities.torch_devices:
        device = torch.device("cpu")
    elif any(label.startswith("cuda") for label in capabilities.torch_devices):
        if not torch.cuda.is_available():
            return
        device = torch.device("cuda", index=torch.cuda.current_device())
    else:
        return
    result = backend.step_tensor(
        torch.zeros((backend.num_envs, backend.num_actuators), dtype=torch.float32, device=device)
    )
    if result is not None and "completion" in result:
        result["completion"].wait_before_read()
    wrench = backend.get_floating_root_servo_wrench(body_name)
    np.testing.assert_array_equal(wrench.force, 0.0)
    np.testing.assert_array_equal(wrench.torque, 0.0)

    rows = torch.tensor([0], dtype=torch.int64, device=device)
    qpos = np.asarray(backend.get_default_qpos(), dtype=np.float32)
    qvel = np.asarray(backend.get_init_qvel(), dtype=np.float32)
    backend.set_state_tensor(
        rows,
        torch.as_tensor(qpos[None], device=device).contiguous(),
        torch.as_tensor(qvel[None], device=device).contiguous(),
    )
    gains = backend.get_floating_root_servo_gains(body_name)
    for name in ("kp_t", "kd_t", "kp_r", "kd_r"):
        values = np.asarray(getattr(gains, name))
        np.testing.assert_array_equal(values[0], 1.0)
        if backend.num_envs > 1:
            np.testing.assert_array_equal(values[1:], 0.0)


def assert_generalized_force_conformance(backend: SimBackend) -> None:
    """Exercise the declared persistent joint_f lifecycle with a zero wrench.

    Engine-owned tests cover nonzero dynamics, coordinate conversion, channel
    addition, and reset persistence. This public check verifies only the common
    tensor shape, stepping, selected-reset, and explicit-clear boundaries without
    assuming that every adapter supports nonzero forces on every joint type.
    """
    capabilities = backend.get_tensor_capabilities()
    assert capabilities.generalized_force_injection
    try:
        import torch
    except ImportError:
        return
    if "cpu" in capabilities.torch_devices:
        device = torch.device("cpu")
    elif any(label.split(":", maxsplit=1)[0] == "cuda" for label in capabilities.torch_devices):
        if not torch.cuda.is_available():
            return
        device = torch.device("cuda", index=torch.cuda.current_device())
    else:
        return

    widths = backend.get_public_state_widths()
    joint_f = torch.zeros((backend.num_envs, widths.nv), dtype=torch.float32, device=device)
    ctrl = torch.zeros(
        (backend.num_envs, backend.num_actuators), dtype=torch.float32, device=device
    )
    backend.set_generalized_force_tensor(joint_f=joint_f)
    backend.step_tensor(ctrl)

    rows = torch.tensor([0], dtype=torch.int64, device=device)
    qpos = torch.as_tensor(
        np.asarray(backend.get_default_qpos(), dtype=np.float32)[None], device=device
    ).contiguous()
    qvel = torch.as_tensor(
        np.asarray(backend.get_init_qvel(), dtype=np.float32)[None], device=device
    ).contiguous()
    backend.set_state_tensor(rows, qpos, qvel)
    backend.step_tensor(ctrl)
    backend.set_generalized_force_tensor(joint_f=torch.zeros_like(joint_f))


def assert_backend_conformance(backend: SimBackend) -> None:
    """Run cheap shape/lifecycle checks against a materialized backend."""
    # Adapters may defer pool/worker allocation until the explicit cold-path
    # materialize hook. Conformance owns that lifecycle transition so a minimal
    # adapter test can construct, validate, and exercise the public contract.
    materialize = getattr(backend, "materialize", None)
    if callable(materialize):
        materialize()
    assert backend.num_envs > 0
    lifecycle = backend.get_tensor_capabilities()
    assert lifecycle.execution == backend.get_tensor_execution()
    names = backend.get_deformable_names()
    assert backend.num_actuators >= 0
    if names:
        assert_deformable_backend_conformance(backend)
    assert BackendCapability.RESET in backend.capability_flags
    assert BackendCapability.STATE_READ in backend.capability_flags
    if backend.get_play_capabilities().supports_physics_state_playback:
        assert_physics_state_playback_conformance(backend)
    if lifecycle.generalized_force_injection:
        assert_generalized_force_conformance(backend)
    if lifecycle.packed_reset:
        assert_packed_reset_conformance(backend)
    assert_reset_randomization_conformance(backend)


def assert_reset_randomization_conformance(backend: SimBackend) -> None:
    """Assert one declared reset term round-trips through the torch-first payload.

    Write non-baseline values for one declared non-delta term through
    ``set_state_tensor`` on a declared Torch device, then re-read the term
    baseline in a fresh transaction — a new packed reset transaction when
    declared, otherwise a fresh ``get_reset_term_default`` read — and assert
    the written values come back. Torch is optional here; without it the check
    skips, matching the packed reset conformance pattern.
    """
    capabilities = backend.get_dr_capabilities()
    if not capabilities.supported_reset_terms:
        return
    try:
        import torch
    except ImportError:
        return

    tensor_capabilities = backend.get_tensor_capabilities()
    if "cpu" in tensor_capabilities.torch_devices:
        device = torch.device("cpu")
    elif any(
        label.split(":", maxsplit=1)[0] == "cuda" for label in tensor_capabilities.torch_devices
    ):
        if not torch.cuda.is_available():
            return
        device = torch.device("cuda", index=torch.cuda.current_device())
    else:
        return

    terms = sorted(capabilities.supported_reset_terms - _RESET_DELTA_TERMS)
    if not terms:
        return
    # Prefer kp: actuator gains accept arbitrary finite values on every adapter.
    term = "kp" if "kp" in terms else terms[0]
    tail_ndim = _RESET_TERM_TAIL_NDIMS[term]
    default = np.asarray(backend.get_reset_term_default(term), dtype=np.float32)
    if default.size == 0 or default.ndim not in (tail_ndim, tail_ndim + 1):
        return
    row = default if default.ndim == tail_ndim else default[0]
    written = np.asarray(row, dtype=np.float32) + np.float32(0.05)
    values = torch.as_tensor(written[None], dtype=torch.float32, device=device).contiguous()

    default_qpos = np.asarray(backend.get_default_qpos(), dtype=np.float32)
    default_qvel = np.asarray(backend.get_init_qvel(), dtype=np.float32)
    qpos = torch.as_tensor(default_qpos[None], dtype=torch.float32, device=device).contiguous()
    qvel = torch.as_tensor(default_qvel[None], dtype=torch.float32, device=device).contiguous()
    rows = torch.tensor([0], dtype=torch.int64, device=device)
    backend.set_state_tensor(rows, qpos, qvel, TensorResetRandomizationPayload(**{term: values}))

    if tensor_capabilities.packed_reset:
        transaction = backend.bind_packed_reset(device=device)
        baseline = transaction.baseline(term)
        assert baseline.shape[0] == backend.num_envs
        read_row = baseline[0].detach().cpu().numpy()
    else:
        refreshed = np.asarray(backend.get_reset_term_default(term), dtype=np.float32)
        read_row = refreshed if refreshed.ndim == tail_ndim else refreshed[0]
    expected = written
    if term in {"kp", "kd"} and capabilities.supports_actuator_gain_masks:
        target_mask = backend.get_reset_term_target_mask(term)
        if target_mask is not None:
            mask = np.asarray(target_mask, dtype=bool)
            if mask.shape != row.shape:
                raise AssertionError(
                    f"{term} target mask shape {mask.shape} does not match reset row {row.shape}"
                )
            expected = np.where(mask, written, row)
    np.testing.assert_allclose(read_row, expected, rtol=1e-4, atol=1e-5)


def assert_packed_reset_conformance(backend: SimBackend) -> None:
    """Validate the staged packed reset contract of a declaring backend."""
    capabilities = backend.get_tensor_capabilities()
    assert capabilities.device_reset_randomization, (
        "packed_reset requires device_reset_randomization"
    )
    assert capabilities.packed_reset_fields, "packed_reset requires at least one field"

    try:
        import torch
    except ImportError:
        return

    if "cpu" in capabilities.torch_devices:
        device = torch.device("cpu")
    elif any(label.split(":", maxsplit=1)[0] == "cuda" for label in capabilities.torch_devices):
        if not torch.cuda.is_available():
            return
        device = torch.device("cuda", index=torch.cuda.current_device())
    else:
        return

    transaction = backend.bind_packed_reset(device=device)
    state = backend.get_state_views(("qpos", "qvel"), device=device)
    qpos = state["qpos"][0].detach().to(device=device, dtype=torch.float32).clone()
    qvel = state["qvel"][0].detach().to(device=device, dtype=torch.float32).clone()
    transaction.set_state_default(qpos, qvel)
    rows = torch.tensor([0], dtype=torch.int64, device=device)
    transaction.begin_state(rows)
    written_qpos = torch.full((1, qpos.numel()), 0.5, dtype=torch.float32, device=device)
    written_qvel = torch.full((1, qvel.numel()), -0.25, dtype=torch.float32, device=device)
    transaction.write_state(
        rows,
        qpos_values=written_qpos,
        qvel_values=written_qvel,
    )

    # Delta terms (base_mass_delta/base_com_offset) merge against a baseline
    # and require a base body, so exercise a plain absolute field here.
    fields = sorted(capabilities.packed_reset_fields - _RESET_DELTA_TERMS)
    assert fields, "packed_reset requires at least one non-delta field"
    field = fields[0]
    baseline = transaction.baseline(field)
    assert baseline.shape[0] == backend.num_envs
    field_rows = baseline.index_select(0, rows)
    transaction.write_model_field(field, rows, field_rows)
    result = transaction.commit(rows)
    timing = result.get("timing", {})
    assert {"packed_reset_compose_ms", "packed_reset_commit_ms", "packed_reset_total_ms"} <= set(
        timing
    )

    views = backend.get_state_views(("qpos", "qvel"), device=device)
    torch.testing.assert_close(views["qpos"][rows], written_qpos)
    torch.testing.assert_close(views["qvel"][rows], written_qvel)

    reset_mask = torch.zeros(backend.num_envs, dtype=torch.bool, device=device)
    reset_mask[rows] = True
    transaction.begin_state_mask(reset_mask)
    transaction.write_state_mask(
        reset_mask,
        qpos_values=written_qpos.expand(backend.num_envs, -1).contiguous(),
        qvel_values=written_qvel.expand(backend.num_envs, -1).contiguous(),
    )
    result = transaction.commit_mask(reset_mask)
    timing = result.get("timing", {})
    assert {"packed_reset_compose_ms", "packed_reset_commit_ms", "packed_reset_total_ms"} <= set(
        timing
    )
    views = backend.get_state_views(("qpos", "qvel"), device=device)
    torch.testing.assert_close(views["qpos"][rows], written_qpos)
    if backend.num_envs > 1:
        false_rows = torch.ones(backend.num_envs, dtype=torch.bool, device=device)
        false_rows[rows] = False
        torch.testing.assert_close(views["qpos"][false_rows], state["qpos"][false_rows])


def assert_physics_state_playback_conformance(backend: SimBackend) -> None:
    """Validate the physics-state playback contract of a materialized backend."""
    layout = backend.get_physics_state_layout()
    snapshot = np.asarray(backend.get_physics_state())
    expected = (backend.num_envs, layout.state_width)
    assert snapshot.shape == expected, (
        f"physics-state snapshot must have shape {expected}, got {snapshot.shape}"
    )
    parts = layout.split_state(snapshot)
    assert np.isfinite(parts.qpos).all(), "physics-state snapshot qpos is not finite"
    assert np.isfinite(parts.qvel).all(), "physics-state snapshot qvel is not finite"

    _assert_playback_model_loadable(backend)

    if type(backend).set_physics_state is not SimBackend.set_physics_state:
        backend.set_physics_state(snapshot)
        restored = np.asarray(backend.get_physics_state())
        assert restored.shape == snapshot.shape
        np.testing.assert_allclose(restored, snapshot, rtol=1e-5, atol=1e-6)

    if layout.nmocap > 0:
        assert backend.get_play_capabilities().supports_mocap_playback, (
            "backend snapshots carry a mocap tail but do not declare supports_mocap_playback"
        )
        mocap_pos, mocap_quat = backend.get_playback_mocap_state(0)
        assert np.asarray(mocap_pos).shape == (layout.nmocap, 3)
        assert np.asarray(mocap_quat).shape == (layout.nmocap, 4)
        assert np.isfinite(mocap_pos).all() and np.isfinite(mocap_quat).all()
        assert parts.mocap_pos is not None and parts.mocap_quat is not None


def _assert_playback_model_loadable(backend: SimBackend) -> None:
    """Check that the playback model is an ``MjModel`` or a compilable file."""
    try:
        model = backend.get_playback_model()
    except (ValueError, IndexError):
        # Fixed-variant backends require an explicit per-env index.
        model = backend.get_playback_model(0)
    try:
        import mujoco
    except ImportError:
        # The base package must not hard-depend on MuJoCo; adapter suites with
        # the runtime installed re-check loadability through their own tests.
        return
    if isinstance(model, mujoco.MjModel):
        return
    assert isinstance(model, (str, PathLike)), (
        f"playback model must be an MjModel or a model file path, got {type(model).__name__}"
    )
    path = str(model)
    if path.endswith(".mjb"):
        mujoco.MjModel.from_binary_path(path)
    else:
        mujoco.MjModel.from_xml_path(path)


def _expect_error(error_type: type[Exception], fn, *args, **kwargs) -> None:
    """Fail unless ``fn(*args, **kwargs)`` raises ``error_type``."""
    try:
        fn(*args, **kwargs)
    except error_type:
        return
    raise AssertionError(f"expected {error_type.__name__}")


def _assert_pose_view(view: Any, body_names: Sequence[str], num_envs: int) -> Any:
    """Check one pose view against the shape, dtype, layout, and quaternion contract."""
    import torch

    count = len(body_names)
    assert isinstance(view, PoseTensorView), (
        f"a pose view must be a PoseTensorView, got {type(view).__name__}"
    )
    assert tuple(view.body_names) == tuple(body_names), (
        f"pose view bodies {tuple(view.body_names)} do not match the bound order "
        f"{tuple(body_names)}"
    )
    device = None
    for label, tensor, width in (("pos_w", view.pos_w, 3), ("quat_w", view.quat_w, 4)):
        assert isinstance(tensor, torch.Tensor), f"pose {label} must be a Torch tensor"
        assert tensor.dtype == torch.float32, f"pose {label} must be float32, got {tensor.dtype}"
        assert tuple(tensor.shape) == (num_envs, count, width), (
            f"pose {label} must have shape {(num_envs, count, width)}, got {tuple(tensor.shape)}"
        )
        assert bool(torch.isfinite(tensor).all()), f"pose {label} must be finite"
        strides = tensor.stride()
        assert strides[-1] == 1 and all(step > 0 for step in strides), (
            f"pose {label} must have positive strides with innermost stride one, got {strides}"
        )
        if device is None:
            device = tensor.device
        assert tensor.device == device, "pose pos_w and quat_w must share one device"
    norms = view.quat_w.norm(dim=-1)
    assert bool(torch.allclose(norms, torch.ones_like(norms), atol=1e-4)), (
        "pose quaternions must be unit wxyz"
    )
    return device


def assert_body_pose_provider_conformance(backend: SimBackend, *, device: Any = None) -> None:
    """Assert that ``backend`` serves the body-pose plane of the perception contract.

    The check drives the public surface only: the capability negotiation,
    body order and selection, stable storage, the device and transfer
    declaration, repeated reads, close, and the error diagnostics of
    :meth:`~unisim.backend.base.SimBackend.bind_body_pose`. It reads the
    current physics state and never steps.
    """
    import torch

    require_perception_support(backend.get_perception_capabilities(), "body_pose")
    source = backend.bind_body_pose(device=device)
    try:
        names: tuple[str, ...] = tuple(source.body_names)
        num_envs = int(backend.num_envs)
        assert names, "a body pose source must name at least one body"
        first, *_rest = names
        assert source.num_envs == num_envs
        view = source.pose_view()
        device = _assert_pose_view(view, names, num_envs)
        declared = torch.device(source.device)
        assert declared.type == device.type and declared.index in (None, device.index), (
            f"the pose source declares device {source.device} but publishes on {device}"
        )
        again = source.pose_view()
        assert again.pos_w.data_ptr() == view.pos_w.data_ptr(), "pose pos_w storage must be stable"
        assert again.quat_w.data_ptr() == view.quat_w.data_ptr(), (
            "pose quat_w storage must be stable"
        )
        stats = source.transfer_stats
        for key in _POSE_TRANSFER_STATS:
            assert key in stats, f"a pose source must count {key} in transfer_stats"
        assert stats["publication_count"] >= 2
        bridge = backend.get_tensor_execution() is TensorExecution.HOST_BRIDGE
        expected_transfer = PoseTransfer.PACKED_PACKET if bridge else PoseTransfer.ALIASED
        assert source.transfer is (
            PoseTransfer.PACKED_PACKET if bridge else PoseTransfer.ALIASED
        ), (
            f"a {backend.get_tensor_execution()} backend must declare its pose transfer as "
            f"{expected_transfer}, got {source.transfer}"
        )
        if not bridge:
            assert (
                stats["h2d_count"] == stats["d2h_count"] == stats["synchronization_count"] == 0
            ), "an aliased pose source must not transfer or synchronize"
        positions = view.pos_w.detach().to("cpu", torch.float64).numpy()
        quaternions = view.quat_w.detach().to("cpu", torch.float64).numpy()
        selections: list[tuple[str, ...]] = [(names[-1],)]
        if len(names) >= 2:
            selections.append((names[1], names[0]))
        for selection in selections:
            chosen = backend.bind_body_pose(selection, device=device)
            try:
                chosen_view = chosen.pose_view()
                _assert_pose_view(chosen_view, selection, num_envs)
                columns = [names.index(name) for name in selection]
                np.testing.assert_allclose(
                    chosen_view.pos_w.detach().to("cpu", torch.float64).numpy(),
                    positions[:, columns],
                    atol=1e-6,
                )
                np.testing.assert_allclose(
                    chosen_view.quat_w.detach().to("cpu", torch.float64).numpy(),
                    quaternions[:, columns],
                    atol=1e-6,
                )
            finally:
                chosen.close()
        _expect_error(TypeError, backend.bind_body_pose, first, device=device)
        _expect_error(ValueError, backend.bind_body_pose, (), device=device)
        _expect_error(ValueError, backend.bind_body_pose, (first, first), device=device)
        _expect_error(KeyError, backend.bind_body_pose, ("__unisim_missing_body__",), device=device)
    finally:
        source.close()
    _expect_error(RuntimeError, source.pose_view)
    source.close()
    _expect_error(RuntimeError, source.pose_view)


#: Maximum trace distance of the contract rays; a miss reports exactly it.
_CONTRACT_MAX_DISTANCE = 6.0

#: Frozen hit distance of every contract ray: one row per environment of
#: :data:`~unisim.perception.contract_scene.CONTRACT_QPOS`, one column per
#: ray of :func:`_contract_rays`. A face ray meets a flat face of the body's
#: collision cube at ``_CONTRACT_FACE`` and, once the body has yaws by 45
#: degrees, meets it edge-on at ``_CONTRACT_EDGE``.
_CONTRACT_FACE = 0.95
_CONTRACT_EDGE = 1.0 - 0.05 * 2**0.5
_CONTRACT_RAY_DISTANCE = np.array(
    [
        [
            0.65,
            0.65,
            0.48,
            2.0,
            _CONTRACT_FACE,
            _CONTRACT_FACE,
            _CONTRACT_MAX_DISTANCE,
            0.96 * 2**0.5,
            1.00,
        ],
        [
            1.00,
            0.65,
            0.48,
            2.0,
            _CONTRACT_FACE,
            _CONTRACT_FACE,
            _CONTRACT_MAX_DISTANCE,
            0.96 * 2**0.5,
            1.00,
        ],
        [
            1.00,
            0.65,
            0.48,
            2.0,
            _CONTRACT_EDGE,
            _CONTRACT_EDGE,
            _CONTRACT_MAX_DISTANCE,
            0.96 * 2**0.5,
            0.65,
        ],
        [
            1.00,
            0.65,
            0.48,
            2.0,
            _CONTRACT_EDGE,
            _CONTRACT_EDGE,
            _CONTRACT_MAX_DISTANCE,
            0.96 * 2**0.5,
            1.00,
        ],
    ]
)

#: The geom every contract ray hits, or ``None`` for a miss.
_CONTRACT_RAY_GEOMS: tuple[tuple[str | None, ...], ...] = (
    ("pad", "pad", "table_top", "floor", "pad", "pad", None, "table_top", "floor"),
    ("floor", "pad", "table_top", "floor", "pad", "pad", None, "table_top", "floor"),
    ("floor", "pad", "table_top", "floor", "pad", "pad", None, "table_top", "pad"),
    ("floor", "pad", "table_top", "floor", "pad", "pad", None, "table_top", "floor"),
)

#: Width and height in pixels of the contract render vector.
_CONTRACT_IMAGE_SIZE = 64

#: Contract render vector through the ``top`` camera: a world-space target on
#: a surface, the geom that must show there, and the surface's z-depth. The
#: ball target slides with ``base``; the others are static.
_CONTRACT_TOP_TARGETS: tuple[tuple[tuple[float, float, float], str, float], ...] = (
    ((-1.0, 0.0, 0.4), "ball", 2.6),
    ((0.5, 0.0, 0.52), "table_top", 2.48),
    ((1.0, -1.0, 0.0), "floor", 3.0),
)

_POSE_TRANSFER_STATS = (
    "publication_count",
    "h2d_count",
    "h2d_bytes",
    "d2h_count",
    "d2h_bytes",
    "synchronization_count",
)


def _contract_rays() -> tuple[np.ndarray, np.ndarray]:
    """Return the per-environment origins and unit directions of the contract rays.

    Columns 1, 4, and 5 start from where the contract scene puts the body's
    off-axis collision cube and look down at it or into its ``+x`` and ``-y``
    faces. Column 0 looks down at the cube's rest position, column 8 at where
    a positive yaw carries it, so a body that slid, turned the wrong way, or
    turned about the wrong axis is not where the ray looks. Column 2 lands on
    the long side of the turned table, which an unturned table would miss;
    column 6 leaves the scene; column 7 is an oblique unit-length ray.
    """
    count = CONTRACT_QPOS.shape[0]
    slide, yaw = CONTRACT_QPOS[:, 0], CONTRACT_QPOS[:, 1]
    centre_x = -1.0 + slide + 0.15 * np.cos(yaw)
    centre_y = 0.15 * np.sin(yaw)
    directions = np.zeros((count, 9, 3), dtype=np.float64)
    for index, direction in enumerate(
        (
            (0.0, 0.0, -1.0),
            (0.0, 0.0, -1.0),
            (0.0, 0.0, -1.0),
            (0.0, 0.0, -1.0),
            (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 2**-0.5, -(2**-0.5)),
            (0.0, 0.0, -1.0),
        )
    ):
        directions[:, index] = direction
    origins = np.zeros((count, 9, 3), dtype=np.float64)
    origins[:, 0] = (-0.85, 0.0, 1.0)
    origins[:, 1] = np.stack((centre_x, centre_y, np.ones(count)), axis=1)
    origins[:, 2] = (0.5, 0.25, 1.0)
    origins[:, 3] = (3.0, 3.0, 2.0)
    origins[:, 4] = np.stack((centre_x + 1.0, centre_y, np.full(count, 0.3)), axis=1)
    origins[:, 5] = np.stack((centre_x, centre_y - 1.0, np.full(count, 0.3)), axis=1)
    origins[:, 6] = (-1.0, 0.0, 1.0)
    origins[:, 7] = (0.5, -1.0, 1.48)
    origins[:, 8] = (-1.0 + 0.15 * 2**-0.5, 0.15 * 2**-0.5, 1.0)
    return origins, directions


def _assert_contract_pose(view: Any, qpos: np.ndarray) -> None:
    """Check that a pose view reproduces the analytic pose of the contract scene."""
    import torch

    expected = contract_pose(qpos)
    positions = view.pos_w.detach().to("cpu", torch.float64).numpy()
    quaternions = view.quat_w.detach().to("cpu", torch.float64).numpy()
    for column, name in enumerate(view.body_names):
        np.testing.assert_allclose(positions[:, column], expected[name][0], atol=2e-5)
        np.testing.assert_allclose(quaternions[:, column], expected[name][1], atol=2e-5)


#: Contract rays whose origin does not depend on the body state, so they give
#: the same answer wherever a selected reset left the other environments.
_CONTRACT_FIXED_RAYS = (0, 2, 3, 6, 7, 8)


def _assert_contract_rays(
    stack: PerceptionStack,
    device: Any,
    state_rows: Sequence[int],
    *,
    columns: Sequence[int] = tuple(range(9)),
) -> None:
    """Trace the contract rays and compare every hit with the frozen vector.

    ``state_rows`` names, per environment, the row of the frozen vector that
    holds its state. The origins of the other rays follow the authored body
    state of :data:`~unisim.perception.contract_scene.CONTRACT_QPOS`, so after
    a selected reset pass ``_CONTRACT_FIXED_RAYS`` as ``columns``.
    """
    import torch

    caster, collision = stack.ray_caster, stack.collision
    assert caster is not None and collision is not None
    origins, directions = _contract_rays()
    geom_ids = caster.get_ray_capabilities().supports_geom_id
    result = caster.trace_tensor(
        torch.tensor(origins, dtype=torch.float32, device=device),
        torch.tensor(directions, dtype=torch.float32, device=device),
        _CONTRACT_MAX_DISTANCE,
        outputs=RayTraceOutputs(geom_id=geom_ids),
    )
    row_ids = np.asarray(state_rows, dtype=np.intp)
    column_ids = np.asarray(columns, dtype=np.intp)
    expected = _CONTRACT_RAY_DISTANCE[row_ids][:, column_ids]
    np.testing.assert_allclose(
        result.distance.detach().to("cpu", torch.float64).numpy()[:, column_ids],
        expected,
        atol=2e-4,
    )
    np.testing.assert_array_equal(
        result.hit.detach().to("cpu").numpy()[:, column_ids], expected != _CONTRACT_MAX_DISTANCE
    )
    if geom_ids:
        names = tuple(collision.geom_names)
        wanted = np.array(
            [
                [names.index(name) if name is not None else -1 for name in _CONTRACT_RAY_GEOMS[row]]
                for row in row_ids
            ]
        )[:, column_ids]
        assert result.geom_id is not None
        np.testing.assert_array_equal(
            result.geom_id.detach().to("cpu").numpy()[:, column_ids], wanted
        )


def _top_camera_pixel(
    point: Sequence[float], camera: CameraSpec, *, lift: float = 0.0
) -> tuple[int, int, float, bool]:
    """Project ``point`` of the environment frame through the ``top`` camera.

    Returns the ``(row, column, z-depth)`` and whether the pixel lies inside
    the image. ``lift`` raises the camera above its frame, which is what an
    environment origin does to a camera that looks at a world-posed body.
    """
    depth = float(camera.offset_pos[2]) + lift - point[2]
    scale = (camera.height / 2) / (depth * math.tan(math.radians(camera.fov_y) / 2))
    row = int(math.floor(camera.height / 2 - point[1] * scale))
    column = int(math.floor(camera.width / 2 + point[0] * scale))
    inside = 0 <= row < camera.height and 0 <= column < camera.width
    return row, column, depth, inside


def _assert_contract_render(
    stack: PerceptionStack,
    camera: CameraSpec,
    slide: np.ndarray,
    *,
    env_origins: Any = None,
) -> None:
    """Render the ``top`` camera and compare target pixels with the frozen vector.

    A fixed camera belongs to its environment frame, so under ``env_origins``
    it moves with the static geometry while a posed body stays where its
    world-space pose put it.
    """
    import torch

    renderer, scene = stack.renderer, stack.render_scene
    assert renderer is not None and scene is not None
    count = CONTRACT_QPOS.shape[0]
    result = renderer.render_tensor(env_origins=env_origins)
    assert tuple(result.rgbd.shape) == (count, 1, camera.height, camera.width, 4), (
        f"the render result must have shape {(count, 1, camera.height, camera.width, 4)}, "
        f"got {tuple(result.rgbd.shape)}"
    )
    rgb = result.rgb.detach().to("cpu", torch.float64).numpy()[:, 0]
    depth = result.depth.detach().to("cpu", torch.float64).numpy()[:, 0, :, :, 0]
    names, colors = tuple(scene.geom_names), np.asarray(scene.geom_colors, dtype=np.float64)[:, :3]
    origins = (
        np.zeros((count, 3), dtype=np.float64)
        if env_origins is None
        else env_origins.detach().to("cpu", torch.float64).numpy()
    )
    for point, geom, surface in _CONTRACT_TOP_TARGETS:
        posed = geom == "ball"
        for env in range(count):
            origin = origins[env]
            x = point[0] + (float(slide[env]) if posed else 0.0)
            relative = (x - origin[0], point[1] - origin[1], point[2]) if posed else (x, *point[1:])
            row, column, expected, inside = _top_camera_pixel(
                relative, camera, lift=origin[2] if posed else 0.0
            )
            if not inside:
                assert posed, f"static {geom} must stay in view of its environment's camera"
                continue
            nearest = names[int(np.argmin(np.linalg.norm(colors - rgb[env, row, column], axis=1)))]
            assert nearest == geom, (
                f"environment {env} pixel ({row}, {column}) must show {geom}, got {nearest} "
                f"with rgb {rgb[env, row, column].tolist()}"
            )
            np.testing.assert_allclose(depth[env, row, column], expected, atol=0.03)


def assert_perception_stack_conformance(
    backend: SimBackend,
    set_qpos: Callable[[np.ndarray], None],
    reset: Callable[[np.ndarray | None], None],
    *,
    ray_caster: RayCasterFactory | None = None,
    renderer: RendererFactory | None = None,
    device: Any = None,
) -> None:
    """Run the frozen perception contract vectors through plugins and a backend.

    ``backend`` must serve the canonical scene of
    :mod:`unisim.perception.contract_scene` with one environment per row of
    :data:`~unisim.perception.contract_scene.CONTRACT_QPOS`. ``set_qpos``
    commits ``(num_envs, 2)`` contract joint coordinates and ``reset``
    restores the authored pose of the selected environment rows, or of every
    row for ``None``. ``ray_caster`` and ``renderer`` are the factories the
    reference consumer, :class:`~unisim.perception.PerceptionStack`, builds
    its plugins from, and the function closes what they build. The vectors
    cover body order, the quaternion convention, static and dynamic rows,
    selected rows, reset, rebuild, close, and the error diagnostics.
    Engine-specific fixtures belong to the adapter suites; this is the shared
    core they all run.
    """
    import torch

    count = CONTRACT_QPOS.shape[0]
    assert int(backend.num_envs) == count, (
        f"the perception contract vectors need {count} environments, the backend has "
        f"{backend.num_envs}"
    )
    _expect_error(ValueError, PerceptionStack, backend)
    stack = PerceptionStack(backend, ray_caster=ray_caster, renderer=renderer, device=device)
    caster, raster = stack.ray_caster, stack.renderer
    camera = None
    try:
        set_qpos(CONTRACT_QPOS)
        view = stack.publish()
        device = _assert_pose_view(view, stack.body_names, count)
        _assert_contract_pose(view, CONTRACT_QPOS)
        assert stack.publish().pos_w.data_ptr() == view.pos_w.data_ptr()
        if caster is not None:
            _assert_contract_rays(stack, device, range(count))
        if raster is not None:
            camera = backend.get_render_cameras(
                ("top",), width=_CONTRACT_IMAGE_SIZE, height=_CONTRACT_IMAGE_SIZE, far=8.0
            )[0]
            raster.bind_cameras((camera,))
            _assert_contract_render(stack, camera, CONTRACT_QPOS[:, 0])
            # A fixed camera follows its environment frame wherever it is placed.
            _assert_contract_render(
                stack,
                camera,
                CONTRACT_QPOS[:, 0],
                env_origins=torch.tensor(
                    [[3.0, -2.0, 0.5], [0.0, 0.0, 0.0], [-40.0, 25.0, 1.0], [1.0, 1.0, 1.0]],
                    dtype=torch.float32,
                    device=device,
                ),
            )

        # A selected reset restores rows 1 and 3 and leaves rows 0 and 2 alone.
        reset(np.array([1, 3]))
        restored_rows = (0, 0, 2, 0)
        _assert_contract_pose(stack.publish(), CONTRACT_QPOS[list(restored_rows)])
        if caster is not None:
            _assert_contract_rays(stack, device, restored_rows, columns=_CONTRACT_FIXED_RAYS)
        if raster is not None and camera is not None:
            _assert_contract_render(stack, camera, CONTRACT_QPOS[list(restored_rows), 0])

        reset(None)
        _assert_contract_pose(stack.publish(), np.zeros_like(CONTRACT_QPOS))
        if raster is not None and camera is not None:
            _assert_contract_render(stack, camera, np.zeros(count))

        rebuildable = all(
            plugin is None or getattr(plugin, read)().supports_rebuild
            for plugin, read in (
                (caster, "get_ray_capabilities"),
                (raster, "get_render_capabilities"),
            )
        )
        if rebuildable:
            set_qpos(CONTRACT_QPOS)
            stack.rebuild()
            _assert_contract_pose(stack.publish(), CONTRACT_QPOS)
            if caster is not None:
                _assert_contract_rays(stack, device, range(count))
            if raster is not None and camera is not None:
                raster.bind_cameras((camera,))
                _assert_contract_render(stack, camera, CONTRACT_QPOS[:, 0])
    finally:
        stack.close()
    stack.close()
    _expect_error(RuntimeError, stack.publish)
