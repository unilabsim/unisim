"""Pure-NumPy reference ray caster used by contract tests and examples.

The fake caster implements analytic ray-vs-primitive intersection for the
contract's primitive set (plane, sphere, box, cylinder, capsule, ellipsoid)
and triangle-mesh intersection with no optional SDK. Mesh geoms require the
public ``RayCollisionDescription`` companion; unsupported rich-query requests
fail closed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from unisim.errors import BackendError, UnsupportedCapabilityError
from unisim.scene.entity_state import inverse_rotate_vector, rotate_vector

from .descriptors import GeomType
from .fake_tensor import TensorPoseSource, tensor_rows, validated_cpu_tensor
from .ray_query import (
    RayCaster,
    RayCasterCapabilities,
    RayCollisionDescription,
    RaySceneDescription,
    RayTraceFilter,
    RayTraceOutputs,
    RayTraceTensorResult,
)

_EPS = 1e-12
_TensorResultKey = tuple[int, bool, bool, bool, bool]

_POSITIVE_SIZE_DIMS = {
    GeomType.SPHERE: (0,),
    GeomType.BOX: (0, 1, 2),
    GeomType.CYLINDER: (0, 1),
    GeomType.CAPSULE: (0, 1),
    GeomType.ELLIPSOID: (0, 1, 2),
}


def _quat_multiply(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Compose two unit wxyz quaternion batches."""
    w1, x1, y1, z1 = np.moveaxis(first, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(second, -1, 0)
    return np.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        axis=-1,
    )


def _sphere_candidate(
    origin: np.ndarray, direction: np.ndarray, radius: float, center_z: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return the entry distance and local normal of a sphere centered on the z axis."""
    oc = origin.copy()
    oc[..., 2] -= center_z
    half_b = np.sum(oc * direction, axis=-1)
    c = np.sum(oc * oc, axis=-1) - radius * radius
    disc = half_b * half_b - c
    root = np.sqrt(np.maximum(disc, 0.0))
    t = np.where(disc >= 0.0, -half_b - root, np.inf)
    t = np.where(t < 0.0, -half_b + root, t)
    t = np.where((disc >= 0.0) & (t >= 0.0), t, np.inf)
    point = oc + t[..., None] * direction
    normal = point / radius
    return t, normal


def _intersect_plane(
    origin: np.ndarray, direction: np.ndarray, size: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    del size  # the contract plane is the infinite local z = 0 plane
    dz = direction[..., 2]
    parallel = np.abs(dz) <= _EPS
    t = np.where(parallel, np.inf, -origin[..., 2] / np.where(parallel, 1.0, dz))
    t = np.where(t >= 0.0, t, np.inf)
    normal = np.broadcast_to(np.array([0.0, 0.0, 1.0]), origin.shape)
    return t, normal.copy()


def _intersect_sphere(
    origin: np.ndarray, direction: np.ndarray, size: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    return _sphere_candidate(origin, direction, float(size[0]))


def _intersect_box(
    origin: np.ndarray, direction: np.ndarray, size: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    near_t = np.full(origin.shape[:-1], -np.inf)
    far_t = np.full(origin.shape[:-1], np.inf)
    for axis in range(3):
        da = direction[..., axis]
        oa = origin[..., axis]
        parallel = np.abs(da) < _EPS
        safe_da = np.where(parallel, 1.0, da)
        low = (-size[axis] - oa) / safe_da
        high = (size[axis] - oa) / safe_da
        slab_near = np.where(parallel, -np.inf, np.minimum(low, high))
        slab_far = np.where(parallel, np.inf, np.maximum(low, high))
        miss = parallel & (np.abs(oa) > size[axis])
        slab_near = np.where(miss, np.inf, slab_near)
        slab_far = np.where(miss, -np.inf, slab_far)
        near_t = np.maximum(near_t, slab_near)
        far_t = np.minimum(far_t, slab_far)
    entry = near_t >= 0.0
    t = np.where(entry, near_t, far_t)
    t = np.where((near_t <= far_t) & (t >= 0.0), t, np.inf)
    point = origin + t[..., None] * direction
    axis = np.argmax(np.abs(point) / size[None, None, :], axis=-1)
    normal = np.zeros_like(origin)
    np.put_along_axis(
        normal, axis[..., None], np.sign(np.take_along_axis(point, axis[..., None], -1)), -1
    )
    return t, normal


def _cylinder_side_candidate(
    origin: np.ndarray, direction: np.ndarray, radius: float, half_length: float
) -> tuple[np.ndarray, np.ndarray]:
    a = direction[..., 0] ** 2 + direction[..., 1] ** 2
    safe_a = np.where(a > _EPS, a, 1.0)
    half_b = origin[..., 0] * direction[..., 0] + origin[..., 1] * direction[..., 1]
    c = origin[..., 0] ** 2 + origin[..., 1] ** 2 - radius * radius
    disc = half_b * half_b - safe_a * c
    root = np.sqrt(np.maximum(disc, 0.0))
    t = np.where(disc >= 0.0, (-half_b - root) / safe_a, np.inf)
    t = np.where(t < 0.0, (-half_b + root) / safe_a, t)
    z = origin[..., 2] + t * direction[..., 2]
    valid = (a > _EPS) & (disc >= 0.0) & (t >= 0.0) & (np.abs(z) <= half_length)
    t = np.where(valid, t, np.inf)
    point = origin + t[..., None] * direction
    normal = np.stack((point[..., 0], point[..., 1], np.zeros_like(point[..., 2])), axis=-1)
    return t, normal / radius


def _cylinder_cap_candidate(
    origin: np.ndarray, direction: np.ndarray, radius: float, cap_z: float
) -> tuple[np.ndarray, np.ndarray]:
    dz = direction[..., 2]
    parallel = np.abs(dz) <= _EPS
    t = np.where(parallel, np.inf, (cap_z - origin[..., 2]) / np.where(parallel, 1.0, dz))
    point = origin + t[..., None] * direction
    radial = point[..., 0] ** 2 + point[..., 1] ** 2
    t = np.where((t >= 0.0) & (radial <= radius * radius), t, np.inf)
    normal = np.zeros_like(origin)
    normal[..., 2] = np.sign(cap_z)
    return t, normal


def _nearest_candidate(
    candidates: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce ``(t, normal)`` candidates to the nearest valid intersection."""
    ts = np.stack([candidate[0] for candidate in candidates], axis=-1)
    normals = np.stack([candidate[1] for candidate in candidates], axis=-2)
    index = np.argmin(ts, axis=-1)
    t = np.take_along_axis(ts, index[..., None], axis=-1)[..., 0]
    normal = np.take_along_axis(normals, index[..., None, None], axis=-2)[..., 0, :]
    return t, normal


def _intersect_cylinder(
    origin: np.ndarray, direction: np.ndarray, size: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    radius, half_length = float(size[0]), float(size[1])
    return _nearest_candidate(
        (
            _cylinder_side_candidate(origin, direction, radius, half_length),
            _cylinder_cap_candidate(origin, direction, radius, half_length),
            _cylinder_cap_candidate(origin, direction, radius, -half_length),
        )
    )


def _intersect_capsule(
    origin: np.ndarray, direction: np.ndarray, size: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    radius, half_length = float(size[0]), float(size[1])
    return _nearest_candidate(
        (
            _cylinder_side_candidate(origin, direction, radius, half_length),
            _sphere_candidate(origin, direction, radius, center_z=half_length),
            _sphere_candidate(origin, direction, radius, center_z=-half_length),
        )
    )


def _intersect_ellipsoid(
    origin: np.ndarray, direction: np.ndarray, size: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    scaled_origin = origin / size
    scaled_direction = direction / size
    norm = np.linalg.norm(scaled_direction, axis=-1, keepdims=True)
    unit_direction = scaled_direction / np.where(norm > _EPS, norm, 1.0)
    t, _ = _sphere_candidate(scaled_origin, unit_direction, 1.0)
    t = t / norm[..., 0]
    point = origin + t[..., None] * direction
    gradient = point / (size * size)
    normal = gradient / np.where(
        np.linalg.norm(gradient, axis=-1, keepdims=True) > _EPS,
        np.linalg.norm(gradient, axis=-1, keepdims=True),
        1.0,
    )
    return t, normal


def _intersect_mesh(
    origin: np.ndarray,
    direction: np.ndarray,
    points: np.ndarray,
    indices: np.ndarray,
    min_distance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect a ray batch with every face using Möller–Trumbore."""

    best_t = np.full(origin.shape[:-1], np.inf)
    best_normal = np.zeros_like(origin)
    for triangle in indices.reshape(-1, 3):
        first = points[triangle[0]]
        second = points[triangle[1]]
        third = points[triangle[2]]
        edge1 = second - first
        edge2 = third - first
        normal = np.cross(edge1, edge2)
        normal_length = np.linalg.norm(normal)
        if normal_length <= _EPS:
            continue
        unit_normal = normal / normal_length

        cross = np.cross(direction, edge2)
        determinant = np.sum(edge1 * cross, axis=-1)
        nonparallel = np.abs(determinant) > _EPS
        safe_determinant = np.where(nonparallel, determinant, 1.0)
        difference = origin - first
        barycentric_u = np.sum(difference * cross, axis=-1) / safe_determinant
        second_cross = np.cross(difference, edge1)
        barycentric_v = np.sum(direction * second_cross, axis=-1) / safe_determinant
        distance = np.sum(edge2 * second_cross, axis=-1) / safe_determinant
        valid = (
            nonparallel
            & (distance >= min_distance)
            & (barycentric_u >= 0.0)
            & (barycentric_v >= 0.0)
            & (barycentric_u + barycentric_v <= 1.0)
            & (distance < best_t)
        )
        best_t = np.where(valid, distance, best_t)
        best_normal = np.where(valid[..., None], unit_normal, best_normal)
    return best_t, best_normal


_INTERSECT_FNS = {
    GeomType.PLANE: _intersect_plane,
    GeomType.SPHERE: _intersect_sphere,
    GeomType.BOX: _intersect_box,
    GeomType.CYLINDER: _intersect_cylinder,
    GeomType.CAPSULE: _intersect_capsule,
    GeomType.ELLIPSOID: _intersect_ellipsoid,
}


@dataclass(frozen=True)
class _RayTraceResult:
    distance: np.ndarray
    hit: np.ndarray
    hit_point: np.ndarray | None
    normal: np.ndarray | None
    geom_id: np.ndarray | None
    body_id: np.ndarray | None


class FakeRayCaster(TensorPoseSource, RayCaster):
    """A dependency-free analytic ray caster with deterministic results.

    Distances, hit flags, and the optional outputs are exact analytic
    intersections computed in float64. The caster declares per-environment
    rays, static filtering, minimum distance, and every optional output on the
    CPU tensor profile. Mesh geoms require a public
    :class:`RayCollisionDescription` companion. Body poses come from the shared
    :class:`~unisim.perception.fake_tensor.TensorPoseSource`.
    """

    caster_type = "fake"

    _ray_capabilities = RayCasterCapabilities(
        supports_per_env_rays=True,
        supports_device_output=True,
        supports_tensor_pose_sync=True,
        supports_tensor_rays=True,
        torch_devices=("cpu",),
        stream_event_ownership="caller",
        supports_hit_point=True,
        supports_tensor_normal=True,
        supports_geom_id=True,
        supports_body_id=True,
        supports_static_filter=True,
        supports_min_distance=True,
        supports_rebuild=True,
    )

    def __init__(
        self,
        num_envs: int = 1,
        num_rays: int = 1,
        *,
        collision: RayCollisionDescription | None = None,
    ) -> None:
        for name, value in (("num_envs", num_envs), ("num_rays", num_rays)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        self._num_envs = num_envs
        self._num_rays = num_rays
        self._scene: RaySceneDescription | None = None
        self._collision: RayCollisionDescription | None = collision
        self._filter_masks: dict[RayTraceFilter, np.ndarray] = {}
        self._tensor_results: dict[_TensorResultKey, RayTraceTensorResult] = {}
        self._pose_body_names: tuple[str, ...] = ()
        self._body_pos = np.zeros((num_envs, 0, 3), dtype=np.float64)
        self._body_quat = np.zeros((num_envs, 0, 4), dtype=np.float64)
        self._release_pose_source()
        self._closed = False

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def num_rays(self) -> int:
        return self._num_rays

    def materialize(self, scene: RaySceneDescription) -> None:
        self._require_open()
        if self._scene is not None:
            raise BackendError("fake ray caster is already materialized")
        if not isinstance(scene, RaySceneDescription):
            raise TypeError("scene must be a RaySceneDescription")
        if GeomType.MESH in scene.geom_types:
            if self._collision is None:
                raise UnsupportedCapabilityError(
                    "fake ray caster mesh support requires a RayCollisionDescription"
                )
            if self._collision.scene is not scene:
                raise ValueError(
                    "ray collision descriptor does not match the bound scene; "
                    "materialize collision.scene"
                )
        elif self._collision is not None and self._collision.scene is not scene:
            raise ValueError(
                "ray collision descriptor does not match the bound scene; "
                "materialize collision.scene"
            )
        for geom_type, size in zip(scene.geom_types, scene.geom_sizes, strict=True):
            required = _POSITIVE_SIZE_DIMS.get(geom_type, ())
            if any(float(size[dim]) <= 0.0 for dim in required):
                raise ValueError(
                    f"fake ray caster requires positive sizes for geom type "
                    f"'{geom_type.value}' dims {required}, got {tuple(size)}"
                )
        self._scene = scene
        if self._collision is None:
            self._collision = RayCollisionDescription(scene=scene)
        self._bind_pose_source(scene.body_names)

    def rebuild(self, collision: RayCollisionDescription) -> None:
        self._require_open()
        self._require_materialized()
        if not isinstance(collision, RayCollisionDescription):
            raise TypeError("collision must be a RayCollisionDescription")
        self._filter_masks.clear()
        self._tensor_results.clear()
        self._release_pose_source()
        self._scene = None
        self._collision = collision
        self.materialize(collision.scene)

    def trace_tensor(
        self,
        ray_origins: Any,
        ray_directions: Any,
        max_distance: float,
        env_ids: Any | None = None,
        outputs: RayTraceOutputs | None = None,
        *,
        min_distance: float = 0.0,
        ray_filter: RayTraceFilter | None = None,
    ) -> RayTraceTensorResult:
        import torch

        self._require_open()
        self._require_materialized()
        self._require_tensor_layout()
        request = self._check_trace_outputs(outputs)
        limit = self._resolve_max_distance(max_distance)
        minimum = self._check_trace_query(max_distance, min_distance, ray_filter)
        origin_rows = None if env_ids is None else int(env_ids.shape[0])
        origins = self._validated_tensor(
            ray_origins, "ray_origins", torch, rays=True, row_count=origin_rows
        )
        directions = self._validated_tensor(
            ray_directions,
            "ray_directions",
            torch,
            rays=True,
            row_count=origin_rows,
            expected_shape=tuple(origins.shape),
        )
        rows = tensor_rows(env_ids, self._num_envs, torch)
        if origins.ndim == 3 and tuple(origins.shape)[0] != rows.size:
            raise ValueError(
                f"per-environment ray batches must have {rows.size} rows, "
                f"got {tuple(origins.shape)[0]}"
            )

        key: _TensorResultKey = (
            int(rows.size),
            request.hit_point,
            request.normal,
            request.geom_id,
            request.body_id,
        )
        result = self._tensor_results.get(key)
        if result is None:
            device = origins.device
            distance = torch.empty((rows.size, self._num_rays), dtype=torch.float32, device=device)
            hit = torch.empty(distance.shape, dtype=torch.bool, device=device)
            result = RayTraceTensorResult(
                distance=distance,
                hit=hit,
                hit_point=(
                    torch.empty((*distance.shape, 3), dtype=torch.float32, device=device)
                    if request.hit_point
                    else None
                ),
                normal=(
                    torch.empty((*distance.shape, 3), dtype=torch.float32, device=device)
                    if request.normal
                    else None
                ),
                geom_id=(
                    torch.empty(distance.shape, dtype=torch.int32, device=device)
                    if request.geom_id
                    else None
                ),
                body_id=(
                    torch.empty(distance.shape, dtype=torch.int32, device=device)
                    if request.body_id
                    else None
                ),
            )
            self._tensor_results[key] = result

        # The CPU reference evaluates analytically through NumPy without any
        # host-device crossing; all public inputs/results remain Torch tensors.
        host = self._trace(
            origins.detach().cpu().numpy(),
            directions.detach().cpu().numpy(),
            limit,
            env_ids=rows,
            outputs=RayTraceOutputs(
                hit_point=request.hit_point,
                normal=request.normal,
                geom_id=request.geom_id,
                body_id=request.body_id,
            ),
            min_distance=minimum,
            ray_filter=ray_filter,
        )
        result.distance.copy_(torch.as_tensor(host.distance))
        result.hit.copy_(torch.as_tensor(host.hit))
        if result.hit_point is not None:
            result.hit_point.copy_(torch.as_tensor(host.hit_point))
        if result.normal is not None:
            result.normal.copy_(torch.as_tensor(host.normal))
        if result.geom_id is not None:
            result.geom_id.copy_(torch.as_tensor(host.geom_id))
        if result.body_id is not None:
            result.body_id.copy_(torch.as_tensor(host.body_id))
        return result

    def _trace(
        self,
        ray_origins: np.ndarray,
        ray_directions: np.ndarray,
        max_distance: float,
        env_ids: Sequence[int] | np.ndarray | None = None,
        outputs: RayTraceOutputs | None = None,
        *,
        min_distance: float = 0.0,
        ray_filter: RayTraceFilter | None = None,
    ) -> _RayTraceResult:
        self._require_open()
        scene = self._require_materialized()
        self._adopt_pose_views()
        request = self._check_trace_outputs(outputs)
        rows = self._resolve_selected_rows(env_ids)
        limit = self._resolve_max_distance(max_distance)
        minimum = self._check_trace_query(max_distance, min_distance, ray_filter)
        origins, directions = self._resolve_ray_batch(ray_origins, ray_directions, rows.size)
        geom_mask = self._geom_mask(ray_filter)

        count = rows.size
        best_t = np.full((count, self._num_rays), np.inf)
        best_geom = np.full((count, self._num_rays), -1, dtype=np.intp)
        best_normal = np.zeros((count, self._num_rays, 3), dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            self._trace_scene(
                scene,
                rows,
                origins,
                directions,
                best_t,
                best_geom,
                best_normal,
                geom_mask=geom_mask,
                min_distance=minimum,
            )

        # Missed rays keep distance clipped to max_distance; normals oppose
        # the ray direction on both entry and exit hits.
        hit = (best_t >= minimum) & (best_t < limit)
        distance = np.where(hit, best_t, limit)
        flip = np.sum(best_normal * directions, axis=-1) > 0.0
        best_normal = np.where(flip[..., None], -best_normal, best_normal)

        hit_point = None
        normal = None
        geom_id = None
        body_id = None
        if request.hit_point:
            hit_point = origins + distance[..., None] * directions
        if request.normal:
            normal = best_normal
        if request.geom_id:
            geom_id = np.where(hit, best_geom, -1)
        if request.body_id:
            body_id = np.where(hit, scene.geom_body_ids[np.maximum(best_geom, 0)], -1)
        return _RayTraceResult(
            distance=distance,
            hit=hit,
            hit_point=hit_point,
            normal=normal,
            geom_id=geom_id,
            body_id=body_id,
        )

    def _trace_scene(
        self,
        scene: RaySceneDescription,
        rows: np.ndarray,
        origins: np.ndarray,
        directions: np.ndarray,
        best_t: np.ndarray,
        best_geom: np.ndarray,
        best_normal: np.ndarray,
        *,
        geom_mask: np.ndarray,
        min_distance: float,
    ) -> None:
        """Intersect every ray with every geom, keeping the nearest hit.

        Intersection helpers intentionally produce inf/nan on misses; the
        caller suppresses the expected floating-point warnings.
        """
        count = rows.size
        for geom_index, geom_type in enumerate(scene.geom_types):
            if not geom_mask[geom_index]:
                continue
            body_id = int(scene.geom_body_ids[geom_index])
            body_quat = self._body_quat[rows, body_id]
            geom_quat = _quat_multiply(body_quat, scene.geom_local_quat[geom_index])
            geom_pos = self._body_pos[rows, body_id] + rotate_vector(
                body_quat, scene.geom_local_pos[geom_index]
            )
            quat = np.broadcast_to(geom_quat[:, None, :], (count, self._num_rays, 4))
            local_origin = inverse_rotate_vector(quat, origins - geom_pos[:, None, :])
            local_direction = inverse_rotate_vector(quat, directions)
            if geom_type == GeomType.MESH:
                collision = self._collision
                assert collision is not None
                assert collision.geom_mesh_ids is not None
                mesh_index = int(collision.geom_mesh_ids[geom_index])
                mesh = collision.meshes[mesh_index]
                t, local_normal = _intersect_mesh(
                    local_origin,
                    local_direction,
                    mesh.points,
                    mesh.indices,
                    min_distance,
                )
            else:
                t, local_normal = _INTERSECT_FNS[geom_type](
                    local_origin, local_direction, scene.geom_sizes[geom_index]
                )
                t = np.where(t >= min_distance, t, np.inf)
            better = (t < best_t) | ((t == best_t) & (geom_index < np.maximum(best_geom, 0)))
            best_t[...] = np.where(better, t, best_t)
            best_geom[...] = np.where(better, geom_index, best_geom)
            world_normal = rotate_vector(quat, local_normal)
            best_normal[...] = np.where(better[..., None], world_normal, best_normal)

    def close(self) -> None:
        self._closed = True
        self._filter_masks.clear()
        self._release_pose_source()
        self._tensor_results.clear()

    def _require_open(self) -> None:
        if self._closed:
            raise BackendError("fake ray caster is closed")

    def _require_materialized(self) -> RaySceneDescription:
        if self._scene is None:
            raise BackendError("fake ray caster must be materialized before querying")
        return self._scene

    def _geom_mask(self, ray_filter: RayTraceFilter | None) -> np.ndarray:
        if ray_filter is None or not ray_filter.has_constraints():
            return np.ones(self._require_materialized().num_geoms, dtype=np.bool_)
        assert self._collision is not None
        mask = self._filter_masks.get(ray_filter)
        if mask is None:
            mask = ray_filter.geom_mask(self._collision)
            mask.setflags(write=False)
            self._filter_masks[ray_filter] = mask
        return mask

    def _require_pose_source(self) -> None:
        self._require_open()
        self._require_materialized()

    def _validated_tensor(
        self,
        value: Any,
        name: str,
        torch: Any,
        *,
        rays: bool = False,
        row_count: int | None = None,
        expected_shape: tuple[int, ...] | None = None,
        allow_packed_strides: bool = False,
    ) -> Any:
        value = validated_cpu_tensor(value, name, torch, allow_packed_strides=allow_packed_strides)
        shape = tuple(value.shape)
        allowed: tuple[tuple[int, ...], ...]
        if rays:
            rows = self._num_envs if row_count is None else row_count
            allowed = ((self._num_rays, 3), (rows, self._num_rays, 3))
            if expected_shape is not None:
                allowed = (expected_shape,)
        else:
            allowed = (expected_shape,) if expected_shape is not None else ()
        if shape not in allowed:
            raise ValueError(f"ray tensor {name} must have one of shapes {allowed}, got {shape}")
        return value


__all__ = ["FakeRayCaster"]
