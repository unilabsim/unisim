"""Pure-NumPy reference batch renderer used by contract tests and examples.

The fake renderer composes the public ray-query reference caster: every visual
geom becomes an analytic ray target, each pixel is one pinhole ray, and depth
is the analytic hit distance projected on the optical axis. Shading is a
headlight Lambert term over the declared geom colors, so depth is exact for
planes, primitives, and mesh faces while RGB is only a deterministic
reference. Transparency fails closed; no optional SDK is required.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .batch_render import (
    BatchRenderer,
    CameraSpec,
    RendererCapabilities,
    RenderGeomType,
    RenderOutputSpec,
    RenderResult,
    RenderSceneDescription,
    RenderTensorResult,
    camera_axes_vectors,
)
from .entity_state import rotate_vector
from .errors import BackendError, UnsupportedCapabilityError
from .fake_ray import FakeRayCaster, _validated_pose_tensor
from .ray_query import (
    RayCollisionDescription,
    RayGeomType,
    RayPoseTensorView,
    RaySceneDescription,
    RayTraceFilter,
    RayTraceOutputs,
)
from .utils.math import np_quat_mul

_AMBIENT = 0.35
_DEFAULT_MAX_RAYS_PER_CHUNK = 1 << 16
_IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


@dataclass(frozen=True)
class _BoundCamera:
    """One camera resolved against the materialized scene."""

    spec: CameraSpec
    body_id: int
    offset_pos: np.ndarray
    offset_quat: np.ndarray
    ray_filter: RayTraceFilter | None
    directions: np.ndarray
    forward: np.ndarray
    cos_forward: np.ndarray


def _pinhole_rays(
    width: int, height: int, fov_y: float, axes: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Return unit camera-frame rays for every pixel and the camera forward axis.

    Pixels are row-major from the top-left corner and sampled at their
    centers. Pixels are square and the principal point is the image center.
    """
    tan_half = math.tan(math.radians(fov_y) / 2.0)
    offsets_x = (np.arange(width) + 0.5 - width / 2.0) / (width / 2.0)
    offsets_y = (height / 2.0 - np.arange(height) - 0.5) / (height / 2.0)
    grid_x, grid_y = np.meshgrid(offsets_x * tan_half * (width / height), offsets_y * tan_half)
    forward, right, up = camera_axes_vectors(axes)
    rays = forward + grid_x[..., None] * right + grid_y[..., None] * up
    rays = rays.reshape(-1, 3)
    return rays / np.linalg.norm(rays, axis=1, keepdims=True), forward


class FakeBatchRenderer(BatchRenderer):
    """A dependency-free analytic renderer with deterministic results.

    Depth is the exact analytic intersection distance projected on the optical
    axis. RGB is the geom color under a camera headlight, and a pixel with no
    surface within the camera's ``far`` distance reports depth ``far`` and
    black. The renderer declares host readback, pose sync, dynamic bodies,
    primitives, meshes, planes, camera filters, rebuild, and CPU tensor
    transport. It renders rows in chunks of a size fixed at construction so
    its ray scratch is bounded; chunking is invisible in the output.
    """

    renderer_type = "fake"

    _render_capabilities = RendererCapabilities(
        supports_host_readback=True,
        supports_pose_sync=True,
        supports_dynamic_bodies=True,
        supports_primitives=True,
        supports_meshes=True,
        supports_plane=True,
        supports_camera_filter=True,
        supports_rebuild=True,
        supports_tensor_pose_sync=True,
        supports_tensor_render=True,
        supports_device_output=True,
        torch_devices=("cpu",),
        stream_event_ownership="caller",
        camera_axes=("opengl", "ros"),
        camera_chunking="fixed",
    )

    def __init__(
        self,
        num_envs: int = 1,
        num_cameras: int = 1,
        width: int = 64,
        height: int = 64,
        *,
        max_rays_per_chunk: int = _DEFAULT_MAX_RAYS_PER_CHUNK,
    ) -> None:
        for name, value in (
            ("num_envs", num_envs),
            ("num_cameras", num_cameras),
            ("width", width),
            ("height", height),
            ("max_rays_per_chunk", max_rays_per_chunk),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        self._num_envs = num_envs
        self._num_cameras = num_cameras
        self._width = width
        self._height = height
        self._chunk_rows = max(1, max_rays_per_chunk // (width * height))
        self._scene: RenderSceneDescription | None = None
        self._caster: FakeRayCaster | None = None
        self._cameras: tuple[_BoundCamera, ...] | None = None
        self._tensor_layout: tuple[str, ...] | None = None
        self._body_pos = np.zeros((num_envs, 0, 3), dtype=np.float64)
        self._body_quat = np.zeros((num_envs, 0, 4), dtype=np.float64)
        self._tensor_results: dict[int, RenderTensorResult] = {}
        self._closed = False

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def num_cameras(self) -> int:
        return self._num_cameras

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def output_spec(self) -> RenderOutputSpec:
        return RenderOutputSpec(self._num_envs, self._num_cameras, self._height, self._width)

    def materialize(self, scene: RenderSceneDescription) -> None:
        self._require_open()
        if self._scene is not None:
            raise BackendError("fake batch renderer is already materialized")
        self._install(scene)

    def update_pose(
        self,
        body_pos: np.ndarray,
        body_quat: np.ndarray,
        env_ids: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        if not self._render_capabilities.supports_pose_sync:
            super().update_pose(body_pos, body_quat, env_ids)
            return
        self._require_open()
        scene = self._require_materialized()
        rows = self._resolve_selected_rows(env_ids)
        pos = np.asarray(body_pos, dtype=np.float64)
        quat = np.asarray(body_quat, dtype=np.float64)
        for name, value in (("body_pos", pos), ("body_quat", quat)):
            expected = (rows.size, scene.num_bodies, 3 if name == "body_pos" else 4)
            if value.shape != expected:
                raise ValueError(f"{name} must have shape {expected}, got {value.shape}")
            if not np.isfinite(value).all():
                raise ValueError(f"{name} must be finite")
        if not np.allclose(np.linalg.norm(quat, axis=-1), 1.0, rtol=1e-5, atol=1e-6):
            raise ValueError("body_quat requires unit wxyz quaternions")
        self._body_pos[rows] = pos
        self._body_quat[rows] = quat

    def bind_pose_layout(self, body_names: Sequence[str]) -> None:
        if not self._render_capabilities.supports_tensor_pose_sync:
            super().bind_pose_layout(body_names)
            return
        self._require_open()
        scene = self._require_materialized()
        if self._tensor_layout is not None:
            raise BackendError("fake batch renderer tensor pose layout is already bound")
        if isinstance(body_names, (str, bytes)) or not isinstance(body_names, Sequence):
            raise TypeError("render tensor body_names must be a sequence of strings")
        names = tuple(body_names)
        if names != scene.body_names:
            raise ValueError(
                f"render tensor body_names must equal the scene body layout "
                f"{scene.body_names}, got {names}"
            )
        self._tensor_layout = names

    def update_pose_tensor(self, pose: RayPoseTensorView) -> None:
        if not self._render_capabilities.supports_tensor_pose_sync:
            super().update_pose_tensor(pose)
            return
        self._require_open()
        scene = self._require_materialized()
        layout = self._require_tensor_layout()
        if not isinstance(pose, RayPoseTensorView):
            raise TypeError("pose must be a RayPoseTensorView")
        if pose.body_names != layout:
            raise ValueError(
                f"render tensor pose body order {pose.body_names} does not match bound "
                f"layout {layout}"
            )
        # Torch is a lazy runtime dependency of the tensor profile only.
        import torch

        shape = (self._num_envs, scene.num_bodies)
        pos_w = _validated_pose_tensor(
            pose.pos_w, "pos_w", torch, expected_shape=(*shape, 3), label="render"
        )
        quat_w = _validated_pose_tensor(
            pose.quat_w, "quat_w", torch, expected_shape=(*shape, 4), label="render"
        )
        self._body_pos[...] = pos_w.detach().cpu().numpy()
        self._body_quat[...] = quat_w.detach().cpu().numpy()

    def bind_cameras(self, cameras: Sequence[CameraSpec]) -> None:
        self._require_open()
        scene = self._require_materialized()
        self._cameras = tuple(
            self._bind_camera(spec, scene) for spec in self._check_camera_binding(cameras)
        )

    def render(
        self,
        env_ids: Sequence[int] | np.ndarray | None = None,
        env_origins: np.ndarray | None = None,
    ) -> RenderResult:
        if not self._render_capabilities.supports_host_readback:
            # The base default raises; this branch only exists for restricted subclasses.
            raise UnsupportedCapabilityError(
                f"{type(self).__name__} does not support host readback "
                "(get_render_capabilities().supports_host_readback is False)"
            )
        self._require_open()
        self._require_materialized()
        self._require_bound_cameras()
        rows = self._resolve_selected_rows(env_ids)
        origins = self._resolve_env_origins(env_origins, rows)
        return RenderResult(rgbd=self._render_rows(rows, origins))

    def render_tensor(
        self,
        env_origins: Any | None = None,
        env_ids: Any | None = None,
    ) -> RenderTensorResult:
        if not self._render_capabilities.supports_device_output:
            return super().render_tensor(env_origins, env_ids)
        self._require_open()
        self._require_materialized()
        self._require_bound_cameras()
        self._require_tensor_layout()
        # Torch is a lazy runtime dependency of the tensor profile only.
        import torch

        if env_origins is not None:
            if not isinstance(env_origins, torch.Tensor):
                raise TypeError("render tensor env_origins must be a torch.Tensor or None")
            if env_origins.device.type != "cpu":
                raise ValueError(
                    f"fake render tensor env_origins must live on cpu, got {env_origins.device}"
                )
            if env_origins.dtype != torch.float32:
                raise TypeError("fake render tensor env_origins must have dtype float32")
            if not bool(env_origins.is_contiguous()):
                raise ValueError(
                    "fake render tensor env_origins must be contiguous; caller "
                    "materialization required"
                )
            if tuple(env_origins.shape) != (self._num_envs, 3):
                raise ValueError(
                    f"fake render tensor env_origins must have shape "
                    f"({self._num_envs}, 3), got {tuple(env_origins.shape)}"
                )
        rows = self._resolve_tensor_rows(env_ids, torch)
        origins = self._resolve_env_origins(
            None if env_origins is None else env_origins.detach().cpu().numpy(), rows
        )
        rgbd = self._render_rows(rows, origins)
        result = self._tensor_results.get(rows.size)
        if result is None:
            result = RenderTensorResult(
                rgbd=torch.empty(
                    (rows.size, self._num_cameras, self._height, self._width, 4),
                    dtype=torch.float16,
                )
            )
            self._tensor_results[rows.size] = result
        result.rgbd.copy_(torch.from_numpy(rgbd.astype(np.float16)))
        return result

    def rebuild(self, scene: RenderSceneDescription) -> None:
        if not self._render_capabilities.supports_rebuild:
            super().rebuild(scene)
            return
        self._require_open()
        self._install(scene)

    def close(self) -> None:
        self._closed = True
        if self._caster is not None:
            self._caster.close()
        self._cameras = None
        self._tensor_layout = None
        self._tensor_results.clear()

    def _install(self, scene: RenderSceneDescription) -> None:
        """Build the ray scene of one scene and reset every pose to the identity."""
        scene = self._require_scene_support(scene)
        env_body = "env_frame"
        while env_body in scene.body_names:
            env_body += "_"
        ray_scene = RaySceneDescription(
            num_bodies=scene.num_bodies + 1,
            geom_types=tuple(
                RayGeomType(RenderGeomType(geom_type).value) for geom_type in scene.geom_types
            ),
            geom_sizes=scene.geom_sizes,
            geom_local_pos=scene.geom_local_pos,
            geom_local_quat=scene.geom_local_quat,
            # Static geoms (body ``-1``) join the environment frame at index 0.
            geom_body_ids=scene.geom_body_ids + 1,
            body_names=(env_body, *scene.body_names),
        )
        if self._caster is not None:
            self._caster.close()
        self._caster = FakeRayCaster(
            num_envs=self._num_envs,
            num_rays=self._width * self._height,
            collision=RayCollisionDescription(
                scene=ray_scene,
                geom_names=scene.geom_names,
                geom_tags=scene.geom_tags,
                meshes=scene.meshes,
                geom_mesh_ids=scene.geom_mesh_ids,
                body_parent_ids=(
                    None
                    if scene.body_parent_ids is None
                    else np.concatenate(([-1], scene.body_parent_ids + 1))
                ),
            ),
        )
        self._caster.materialize(ray_scene)
        self._scene = scene
        self._cameras = None
        self._tensor_layout = None
        self._tensor_results.clear()
        self._body_pos = np.zeros((self._num_envs, scene.num_bodies, 3), dtype=np.float64)
        self._body_quat = np.zeros((self._num_envs, scene.num_bodies, 4), dtype=np.float64)
        self._body_quat[..., 0] = 1.0

    def _bind_camera(self, spec: CameraSpec, scene: RenderSceneDescription) -> _BoundCamera:
        """Resolve one camera's mount and filter names against the scene."""
        body_id = -1
        if spec.mount_body is not None:
            if spec.mount_body not in scene.body_names:
                raise ValueError(
                    f"camera '{spec.name}' mounts body {spec.mount_body!r}, which is "
                    f"not a dynamic body of the scene {scene.body_names}"
                )
            body_id = scene.body_names.index(spec.mount_body)
        ray_filter = None
        if spec.has_filter:
            unknown_bodies = [
                name for name in spec.hidden_body_names if name not in scene.body_names
            ]
            unknown_geoms = [
                name for name in spec.hidden_geom_names if name not in scene.geom_names
            ]
            if unknown_bodies or unknown_geoms:
                raise ValueError(
                    f"camera '{spec.name}' hides identities absent from the scene: "
                    f"{unknown_bodies + unknown_geoms}"
                )
            if spec.hidden_body_names and scene.body_parent_ids is None:
                raise UnsupportedCapabilityError(
                    f"camera '{spec.name}' hides bodies, which requires "
                    "RenderSceneDescription.body_parent_ids"
                )
            hidden_geoms = {scene.geom_names.index(name) for name in spec.hidden_geom_names}
            ray_filter = RayTraceFilter(
                excluded_ancestor_body_ids=(
                    tuple(scene.body_names.index(name) + 1 for name in spec.hidden_body_names)
                    or None
                ),
                allowed_geom_ids=(
                    tuple(
                        index for index in range(scene.num_geoms) if index not in hidden_geoms
                    )
                    if hidden_geoms
                    else None
                ),
            )
        # A site mount composes into the body-frame camera offset on this cold path.
        offset_pos = spec.offset_pos
        offset_quat = spec.offset_quat
        if spec.mount_site is not None:
            offset_pos = spec.mount_site.pos + rotate_vector(spec.mount_site.quat, offset_pos)
            offset_quat = np_quat_mul(spec.mount_site.quat, offset_quat)
        camera_directions, camera_forward = _pinhole_rays(
            spec.width, spec.height, spec.fov_y, spec.axes
        )
        directions = rotate_vector(offset_quat, camera_directions)
        forward = rotate_vector(offset_quat, camera_forward)
        return _BoundCamera(
            spec=spec,
            body_id=body_id,
            offset_pos=offset_pos,
            offset_quat=offset_quat,
            ray_filter=ray_filter,
            directions=directions,
            forward=forward,
            cos_forward=directions @ forward,
        )

    def _render_rows(self, rows: np.ndarray, origins: np.ndarray) -> np.ndarray:
        """Render the selected rows into a fresh ``(rows, cameras, H, W, 4)`` array."""
        cameras = self._require_bound_cameras()
        rgbd = np.zeros(
            (rows.size, self._num_cameras, self._height, self._width, 4), dtype=np.float32
        )
        # The chunk size is fixed at construction and bounds the ray scratch.
        chunk_count = max(1, math.ceil(rows.size / self._chunk_rows))
        for slots in np.array_split(np.arange(rows.size), chunk_count):
            self._sync_caster(rows[slots], origins[slots])
            for camera_index, camera in enumerate(cameras):
                rgbd[slots, camera_index] = self._render_camera(camera, rows[slots])
        return rgbd

    def _sync_caster(self, rows: np.ndarray, origins: np.ndarray) -> None:
        """Pose the environment frame at each origin and the dynamic bodies in world space."""
        if rows.size == 0:
            return
        self._require_caster().update_pose(
            np.concatenate((origins[:, None, :], self._body_pos[rows]), axis=1),
            np.concatenate(
                (np.broadcast_to(_IDENTITY_QUAT, (rows.size, 1, 4)), self._body_quat[rows]),
                axis=1,
            ),
            env_ids=rows,
        )

    def _render_camera(self, camera: _BoundCamera, rows: np.ndarray) -> np.ndarray:
        """Trace every pixel ray of one camera for the selected rows."""
        scene = self._require_materialized()
        count = rows.size
        image = (count, self._height, self._width, 4)
        if count == 0:
            return np.zeros(image, dtype=np.float32)
        spec = camera.spec
        mount_pos = np.zeros((count, 3), dtype=np.float64)
        mount_quat = np.broadcast_to(_IDENTITY_QUAT, (count, 4))
        if camera.body_id >= 0:
            mount_pos = self._body_pos[rows, camera.body_id]
            mount_quat = self._body_quat[rows, camera.body_id]
        cam_pos = mount_pos + rotate_vector(mount_quat, camera.offset_pos)
        directions = rotate_vector(mount_quat[:, None, :], camera.directions[None, :, :])
        result = self._require_caster().trace(
            np.broadcast_to(cam_pos[:, None, :], directions.shape),
            directions,
            # Clip by ray distance so every pixel with a z-depth inside `far` survives.
            spec.far / camera.cos_forward.min(),
            env_ids=rows,
            outputs=RayTraceOutputs(normal=True, geom_id=True),
            ray_filter=camera.ray_filter,
        )
        assert result.normal is not None and result.geom_id is not None
        rgbd = np.zeros((count, camera.directions.shape[0], 4), dtype=np.float32)
        rgbd[..., 3] = np.minimum(
            np.where(result.hit, result.distance * camera.cos_forward[None, :], spec.far),
            spec.far,
        )
        forward_world = rotate_vector(mount_quat, camera.forward)
        lambert = np.clip(-np.sum(result.normal * forward_world[:, None, :], axis=-1), 0.0, 1.0)
        shade = _AMBIENT + (1.0 - _AMBIENT) * lambert
        colors = scene.geom_colors[np.maximum(result.geom_id, 0), :3]
        rgbd[..., :3] = np.where(result.hit[..., None], colors * shade[..., None], 0.0)
        return rgbd.reshape(image)

    def _resolve_tensor_rows(self, env_ids: Any, torch: Any) -> np.ndarray:
        if env_ids is None:
            return np.arange(self._num_envs, dtype=np.intp)
        if not isinstance(env_ids, torch.Tensor):
            raise TypeError("render tensor env_ids must be a torch.Tensor or None")
        if env_ids.dtype != torch.int64 or env_ids.ndim != 1 or not bool(env_ids.is_contiguous()):
            raise TypeError("render tensor env_ids must be a contiguous 1-D int64 tensor")
        return self._resolve_selected_rows(env_ids.detach().cpu().numpy())

    def _require_open(self) -> None:
        if self._closed:
            raise BackendError("fake batch renderer is closed")

    def _require_materialized(self) -> RenderSceneDescription:
        if self._scene is None:
            raise BackendError("fake batch renderer must be materialized before rendering")
        return self._scene

    def _require_caster(self) -> FakeRayCaster:
        self._require_materialized()
        caster = self._caster
        assert caster is not None
        return caster

    def _require_bound_cameras(self) -> tuple[_BoundCamera, ...]:
        if self._cameras is None:
            raise BackendError("fake batch renderer requires bind_cameras before rendering")
        return self._cameras

    def _require_tensor_layout(self) -> tuple[str, ...]:
        if self._tensor_layout is None:
            raise BackendError(
                "fake batch renderer requires bind_pose_layout before tensor queries"
            )
        return self._tensor_layout


__all__ = ["FakeBatchRenderer"]
