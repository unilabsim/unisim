"""Backend-neutral batch camera-render plugin contract.

This module defines the public surface implemented by batch renderer plugins
such as the SpatialRT-backed ``spatialrt`` plugin: a detached visual scene
consumed on the cold path, camera specs that are independent of the scene, a
fixed-shape batched FP16 RGB-D render operation, fine-grained capability
declarations, and fail-closed scene and camera negotiation helpers. The
contract is deliberately array-only and single-scene: ``mujoco.MjModel``,
Warp kernels or arrays, CUDA pointers, streams, light-field assets, and every
other plugin-private type must never cross this boundary.
"""

from __future__ import annotations

import abc
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar

import numpy as np

from .entity_state import selected_state_rows
from .errors import UnsupportedCapabilityError
from .ray_query import RayMeshDescription, RayPoseTensorView, RaySiteFrameDescription


class RenderGeomType(str, Enum):
    """Visual geometry kinds addressable by the batch-render contract.

    Sizes follow the MuJoCo-style primitive conventions of the ray-query
    scene: sphere ``(radius, 0, 0)``; box half extents ``(x, y, z)``;
    cylinder and capsule ``(radius, half_length, 0)`` along the local ``+z``
    axis; ellipsoid semi-axes ``(x, y, z)``. A plane is the infinite local
    ``z = 0`` plane with normal ``+z``.
    """

    PLANE = "plane"
    SPHERE = "sphere"
    BOX = "box"
    CYLINDER = "cylinder"
    CAPSULE = "capsule"
    ELLIPSOID = "ellipsoid"
    MESH = "mesh"


@dataclass(frozen=True)
class RenderSceneDescription:
    """Detached, backend-neutral visual scene consumed by ``materialize``.

    One scene describes every environment. A geom whose ``geom_body_ids`` is
    ``-1`` is static: its local pose is already expressed in the
    environment-local frame and a renderer bakes it into its background. Every
    other geom is attached to the dynamic body it names and expressed in that
    body's frame; a renderer groups those geoms per body into its dynamic
    registry and poses them from the public pose source. Quaternions are unit
    ``wxyz``. ``geom_colors`` are resolved display-referred sRGB RGBA values in
    ``[0, 1]``. ``approximations`` lists the opaque source-qualified labels of
    cold-path conversions that are not faithful to the native renderer. All
    arrays are detached and write-protected on construction.
    """

    body_names: tuple[str, ...]
    geom_types: tuple[RenderGeomType | str, ...]
    geom_sizes: np.ndarray
    geom_local_pos: np.ndarray
    geom_local_quat: np.ndarray
    geom_body_ids: np.ndarray
    geom_colors: np.ndarray
    geom_names: tuple[str, ...] = ()
    geom_tags: tuple[tuple[str, ...], ...] = ()
    meshes: tuple[RayMeshDescription, ...] = ()
    geom_mesh_ids: np.ndarray | None = None
    body_parent_ids: np.ndarray | None = None
    approximations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.body_names, (str, bytes)) or not isinstance(self.body_names, Sequence):
            raise TypeError("render scene body_names must be a sequence of strings")
        body_names = tuple(self.body_names)
        if any(not isinstance(name, str) or not name for name in body_names):
            raise TypeError("render scene body_names must contain non-empty strings")
        if len(set(body_names)) != len(body_names):
            raise ValueError(f"render scene body_names must be unique: {body_names}")
        object.__setattr__(self, "body_names", body_names)
        num_bodies = len(body_names)

        if isinstance(self.geom_types, (str, bytes)) or not isinstance(self.geom_types, Sequence):
            raise TypeError("render scene geom_types must be a sequence of geom type names")
        try:
            geom_types = tuple(RenderGeomType(value) for value in self.geom_types)
        except ValueError as error:
            raise ValueError(f"unknown render scene geom type: {error}") from None
        object.__setattr__(self, "geom_types", geom_types)
        count = len(geom_types)
        if count == 0:
            raise ValueError("render scene must contain at least one geom")

        for name in ("geom_sizes", "geom_local_pos"):
            array = self._float_array(name, getattr(self, name), (count, 3))
            object.__setattr__(self, name, array)
        if np.any(self.geom_sizes < 0.0):
            raise ValueError("render scene geom_sizes must be non-negative")
        quat = self._float_array("geom_local_quat", self.geom_local_quat, (count, 4))
        if not np.allclose(np.linalg.norm(quat, axis=1), 1.0, rtol=1e-5, atol=1e-6):
            raise ValueError("render scene geom_local_quat requires unit wxyz quaternions")
        object.__setattr__(self, "geom_local_quat", quat)
        colors = self._float_array("geom_colors", self.geom_colors, (count, 4), np.float32)
        if np.any(colors < 0.0) or np.any(colors > 1.0):
            raise ValueError("render scene geom_colors must lie in [0, 1]")
        object.__setattr__(self, "geom_colors", colors)

        body_ids = np.array(self.geom_body_ids, copy=True)
        if body_ids.ndim != 1 or body_ids.shape[0] != count or body_ids.dtype.kind not in "iu":
            raise ValueError(
                f"render scene geom_body_ids must be an integer array of shape ({count},)"
            )
        if np.any(body_ids < -1) or np.any(body_ids >= num_bodies):
            raise ValueError("render scene geom_body_ids are outside [-1, num_bodies)")
        body_ids = body_ids.astype(np.intp)
        body_ids.setflags(write=False)
        object.__setattr__(self, "geom_body_ids", body_ids)

        if self.geom_names:
            if len(self.geom_names) != count:
                raise ValueError(
                    f"render scene geom_names must match num_geoms exactly; "
                    f"expected {count}, got {len(self.geom_names)}"
                )
            if len(set(self.geom_names)) != count:
                raise ValueError(f"render scene geom_names must be unique: {self.geom_names}")
            names = tuple(self.geom_names)
        else:
            names = tuple(f"geom_{index}" for index in range(count))
        if any(not isinstance(name, str) or not name for name in names):
            raise TypeError("render scene geom_names must contain non-empty strings")
        object.__setattr__(self, "geom_names", names)

        if self.geom_tags:
            if len(self.geom_tags) != count:
                raise ValueError(
                    f"render scene geom_tags must match num_geoms exactly; "
                    f"expected {count}, got {len(self.geom_tags)}"
                )
            normalized_tags = []
            for tags in self.geom_tags:
                if isinstance(tags, (str, bytes)) or not isinstance(tags, Sequence):
                    raise TypeError("render scene geom_tags must be a sequence of tag sequences")
                values = tuple(tags)
                if any(not isinstance(tag, str) or not tag for tag in values):
                    raise TypeError("render scene geom_tags must be non-empty strings")
                if len(set(values)) != len(values):
                    raise ValueError(f"render scene geom_tags must be unique: {values}")
                normalized_tags.append(tuple(sorted(values)))
            object.__setattr__(self, "geom_tags", tuple(normalized_tags))
        else:
            object.__setattr__(self, "geom_tags", tuple(() for _ in range(count)))

        meshes = tuple(self.meshes)
        if any(not isinstance(mesh, RayMeshDescription) for mesh in meshes):
            raise TypeError("render scene meshes must contain RayMeshDescription values")
        asset_ids = tuple(mesh.asset_id for mesh in meshes)
        if len(set(asset_ids)) != len(asset_ids):
            raise ValueError(f"render mesh asset identities must be unique: {asset_ids}")
        object.__setattr__(self, "meshes", meshes)

        if self.geom_mesh_ids is None:
            mesh_ids = np.full(count, -1, dtype=np.intp)
        else:
            mesh_ids = np.array(self.geom_mesh_ids, copy=True)
            if mesh_ids.ndim != 1 or mesh_ids.shape[0] != count or mesh_ids.dtype.kind not in "iu":
                raise ValueError(
                    f"render scene geom_mesh_ids must be an integer array of shape ({count},)"
                )
            mesh_ids = mesh_ids.astype(np.intp)
        if np.any(mesh_ids < -1) or np.any(mesh_ids >= len(meshes)):
            raise ValueError("render scene geom_mesh_ids are outside [-1, num_meshes)")
        for geom_index, geom_type in enumerate(geom_types):
            is_mesh = mesh_ids[geom_index] >= 0
            if (geom_type == RenderGeomType.MESH) != is_mesh:
                raise ValueError(
                    "render scene mesh geoms must reference a mesh and non-mesh geoms must use -1"
                )
        mesh_ids.setflags(write=False)
        object.__setattr__(self, "geom_mesh_ids", mesh_ids)

        if self.body_parent_ids is None:
            body_parents = None
        else:
            body_parents = np.array(self.body_parent_ids, copy=True)
            if (
                body_parents.ndim != 1
                or body_parents.shape[0] != num_bodies
                or body_parents.dtype.kind not in "iu"
            ):
                raise ValueError(
                    f"render scene body_parent_ids must be an integer array of shape "
                    f"({num_bodies},)"
                )
            body_parents = body_parents.astype(np.intp)
            if body_parents.size and (
                body_parents.min() < -1 or body_parents.max() >= num_bodies
            ):
                raise ValueError("render scene body_parent_ids are outside [-1, num_bodies)")
            for body_index in range(body_parents.shape[0]):
                cursor = body_index
                visited: set[int] = set()
                while cursor >= 0:
                    if cursor in visited:
                        raise ValueError("render scene body_parent_ids must be acyclic")
                    visited.add(cursor)
                    cursor = int(body_parents[cursor])
            body_parents.setflags(write=False)
        object.__setattr__(self, "body_parent_ids", body_parents)

        if isinstance(self.approximations, (str, bytes)) or not isinstance(
            self.approximations, Sequence
        ):
            raise TypeError("render scene approximations must be a sequence of strings")
        approximations = tuple(self.approximations)
        if any(not isinstance(label, str) or not label for label in approximations):
            raise TypeError("render scene approximations must contain non-empty strings")
        if len(set(approximations)) != len(approximations):
            raise ValueError(f"render scene approximations must be unique: {approximations}")
        object.__setattr__(self, "approximations", tuple(sorted(approximations)))

    @staticmethod
    def _float_array(
        name: str, value: np.ndarray, shape: tuple[int, int], dtype: Any = np.float64
    ) -> np.ndarray:
        array = np.array(value, dtype=dtype, copy=True)
        if array.shape != shape:
            raise ValueError(f"render scene {name} must have shape {shape}, got {array.shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"render scene {name} must be finite")
        array.setflags(write=False)
        return array

    @property
    def num_bodies(self) -> int:
        """Number of dynamic bodies whose poses the scene consumes."""
        return len(self.body_names)

    @property
    def num_geoms(self) -> int:
        """Number of visual geoms in the scene description."""
        return len(self.geom_types)

    @property
    def num_meshes(self) -> int:
        """Number of deduplicated mesh assets in the scene description."""
        return len(self.meshes)

    @property
    def has_dynamic_bodies(self) -> bool:
        """Whether any geom is attached to a dynamic body."""
        return bool(self.body_names)

    @property
    def has_plane(self) -> bool:
        """Whether the scene contains an infinite plane."""
        return RenderGeomType.PLANE in self.geom_types

    @property
    def has_primitives(self) -> bool:
        """Whether the scene contains a primitive other than a plane."""
        return any(
            geom_type not in (RenderGeomType.PLANE, RenderGeomType.MESH)
            for geom_type in self.geom_types
        )

    @property
    def has_meshes(self) -> bool:
        """Whether the scene contains a mesh geom."""
        return RenderGeomType.MESH in self.geom_types

    @property
    def has_transparency(self) -> bool:
        """Whether any geom color has an alpha below one."""
        return bool(np.any(self.geom_colors[:, 3] < 1.0))


class CameraAxes(str, Enum):
    """Axis convention of the camera frame that a :class:`CameraSpec` names.

    ``OpenGL`` is the MuJoCo and Vulkan convention: a camera looks along
    ``-Z`` with ``+Y`` up and ``+X`` right. ``ROS`` is the robotics
    convention: a camera looks along ``+X`` with ``+Z`` up and ``-Y``
    right.
    """

    OPENGL = "opengl"
    ROS = "ros"


_CAMERA_AXES: dict[CameraAxes, tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]] = {
    CameraAxes.OPENGL: ((0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    CameraAxes.ROS: ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
}


def camera_axes_vectors(axes: CameraAxes | str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the unit ``(forward, right, up)`` axes of one camera convention.

    ``OpenGL`` looks along ``-Z`` with ``+Y`` up and ``ROS`` looks along ``+X``
    with ``+Z`` up. In both conventions ``right`` is image-right and ``up`` is
    image-up.
    """
    try:
        key = CameraAxes(axes)
    except ValueError:
        raise ValueError(f"unknown camera axes convention: {axes!r}") from None
    forward, right, up = _CAMERA_AXES[key]
    return (
        np.asarray(forward, dtype=np.float64),
        np.asarray(right, dtype=np.float64),
        np.asarray(up, dtype=np.float64),
    )


def _camera_vector(value: Any, name: str, width: int) -> np.ndarray:
    array = np.array(value, dtype=np.float64, copy=True)
    if array.shape != (width,):
        raise ValueError(f"camera {name} must be a vector of shape ({width},), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"camera {name} must be finite")
    array.setflags(write=False)
    return array


def _camera_names(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"camera {name} must be a sequence of strings")
    names = tuple(value)
    if any(not isinstance(item, str) or not item for item in names):
        raise TypeError(f"camera {name} must contain non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError(f"camera {name} must be unique: {names}")
    return tuple(sorted(names))


@dataclass(frozen=True)
class CameraSpec:
    """One perspective pinhole camera, independent of any scene.

    ``width`` and ``height`` are the image resolution in pixels, ``fov_y`` is
    the vertical field of view in degrees, and pixels are square with the
    principal point at the image center. ``offset_pos`` and ``offset_quat``
    place the camera frame in its mount frame; ``axes`` names the convention
    of that frame. ``mount_body=None`` is a camera fixed in the
    environment-local frame. Otherwise the camera follows the world pose of
    that dynamic body, optionally through the site frame ``mount_site``.
    ``far`` is the clipping distance in metres, and a pixel with no visible
    surface within it reports exactly ``far``.

    ``hidden_body_names`` hides every geom whose owning body is listed or
    descends from a listed body, and ``hidden_geom_names`` hides geoms by
    name; both are the camera's self-occlusion filter and resolve against the
    materialized scene when the camera is bound.

    ``far`` is bounded by the finite range of the ``float16`` depth channel.
    """

    name: str
    width: int
    height: int
    fov_y: float
    offset_pos: np.ndarray
    offset_quat: np.ndarray
    axes: CameraAxes | str = CameraAxes.OPENGL
    mount_body: str | None = None
    mount_site: RaySiteFrameDescription | None = None
    far: float = 50.0
    hidden_body_names: tuple[str, ...] = ()
    hidden_geom_names: tuple[str, ...] = ()
    _FLOAT16_MAX: ClassVar[float] = 65504.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise TypeError("camera name must be a non-empty string")
        for name in ("width", "height"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"camera {name} must be an integer")
            if int(value) <= 0:
                raise ValueError(f"camera {name} must be positive")
            object.__setattr__(self, name, int(value))
        fov_y = float(self.fov_y)
        if not np.isfinite(fov_y) or not 0.0 < fov_y < 180.0:
            raise ValueError(f"camera fov_y must lie in (0, 180) degrees, got {self.fov_y!r}")
        object.__setattr__(self, "fov_y", fov_y)
        try:
            object.__setattr__(self, "axes", CameraAxes(self.axes))
        except ValueError:
            raise ValueError(f"unknown camera axes convention: {self.axes!r}") from None
        if self.mount_body is not None and (
            not isinstance(self.mount_body, str) or not self.mount_body
        ):
            raise TypeError("camera mount_body must be a non-empty string or None")
        if self.mount_site is not None:
            if not isinstance(self.mount_site, RaySiteFrameDescription):
                raise TypeError("camera mount_site must be a RaySiteFrameDescription or None")
            if self.mount_body != self.mount_site.body_name:
                raise ValueError(
                    "camera mount_site must belong to mount_body "
                    f"{self.mount_body!r}, got {self.mount_site.body_name!r}"
                )
        far = float(self.far)
        if not np.isfinite(far) or far <= 0.0:
            raise ValueError(f"camera far must be a positive finite distance, got {self.far!r}")
        if far > self._FLOAT16_MAX:
            raise ValueError(
                f"camera far must not exceed the float16 finite range "
                f"{self._FLOAT16_MAX}, got {far!r}"
            )
        object.__setattr__(self, "far", far)
        object.__setattr__(
            self, "offset_pos", _camera_vector(self.offset_pos, "offset_pos", 3)
        )
        quat = _camera_vector(self.offset_quat, "offset_quat", 4)
        if not np.isclose(np.linalg.norm(quat), 1.0, rtol=1e-5, atol=1e-6):
            raise ValueError("camera offset_quat must be a unit wxyz quaternion")
        object.__setattr__(self, "offset_quat", quat)
        object.__setattr__(
            self, "hidden_body_names", _camera_names(self.hidden_body_names, "hidden_body_names")
        )
        object.__setattr__(
            self, "hidden_geom_names", _camera_names(self.hidden_geom_names, "hidden_geom_names")
        )

    @property
    def has_filter(self) -> bool:
        """Whether the camera hides any body or geom."""
        return bool(self.hidden_body_names or self.hidden_geom_names)


@dataclass(frozen=True)
class RendererCapabilities:
    """Fine-grained batch renderer capabilities surfaced through the contract.

    ``supports_host_readback`` covers the NumPy host result path of
    :meth:`BatchRenderer.render` and ``supports_pose_sync`` the NumPy pose
    writes of :meth:`BatchRenderer.update_pose`. ``supports_dynamic_bodies``,
    ``supports_primitives``, ``supports_meshes``, ``supports_plane``, and
    ``supports_transparency`` declare which scene features the renderer
    renders; a scene with an undeclared feature fails closed at
    ``materialize``. ``supports_camera_filter`` covers per-camera
    self-occlusion filters and ``supports_rebuild`` the cold
    :meth:`BatchRenderer.rebuild` replacement.

    ``supports_tensor_pose_sync``, ``supports_tensor_render``, and
    ``supports_device_output`` cover the Torch-native profile of
    :meth:`BatchRenderer.update_pose_tensor` and
    :meth:`BatchRenderer.render_tensor`; ``torch_devices`` enumerates accepted
    Torch device families or exact CUDA indices using the same spelling as
    the backend tensor contract, and ``stream_event_ownership`` names the
    ordering policy, which is ``caller`` only. ``supports_cuda_graph`` declares
    that both tensor operations can be captured and replayed.

    ``camera_axes`` enumerates the axis conventions the renderer honors,
    ``camera_chunking`` is ``none``, ``fixed`` (bounded scratch with a chunk
    size fixed at construction), or ``adaptive`` (a chunk size that follows
    free device memory), and ``min_depth`` is the smallest z-depth in metres
    the renderer can report. ``supports_variants`` and
    ``supports_dynamic_geometry`` are reserved: this contract revision has no
    per-environment scene axis and no runtime geometry transport, so both
    must stay ``False``.
    """

    supports_host_readback: bool = False
    supports_pose_sync: bool = False
    supports_dynamic_bodies: bool = False
    supports_primitives: bool = False
    supports_meshes: bool = False
    supports_plane: bool = False
    supports_transparency: bool = False
    supports_camera_filter: bool = False
    supports_rebuild: bool = False
    supports_variants: bool = False
    supports_dynamic_geometry: bool = False
    supports_tensor_pose_sync: bool = False
    supports_tensor_render: bool = False
    supports_device_output: bool = False
    torch_devices: tuple[str, ...] = ()
    stream_event_ownership: str | None = None
    supports_cuda_graph: bool = False
    camera_axes: tuple[str, ...] = ()
    camera_chunking: str = "none"
    min_depth: float = 0.0

    def __post_init__(self) -> None:
        if self.supports_variants:
            raise ValueError(
                "supports_variants is reserved: the batch-render contract has no "
                "per-environment scene axis"
            )
        if self.supports_dynamic_geometry:
            raise ValueError(
                "supports_dynamic_geometry is reserved: the batch-render contract has no "
                "runtime geometry transport; topology changes go through rebuild"
            )
        if self.supports_tensor_pose_sync and not self.supports_pose_sync:
            raise ValueError(
                "supports_tensor_pose_sync requires supports_pose_sync; tensor "
                "pose sync is a transport profile of the same pose lifecycle"
            )
        if self.supports_device_output and not (
            self.supports_tensor_pose_sync and self.supports_tensor_render
        ):
            raise ValueError("supports_device_output requires the complete tensor render profile")
        if bool(self.torch_devices) != self.supports_device_output:
            raise ValueError(
                "torch_devices must be declared if and only if device output is declared"
            )
        if self.stream_event_ownership not in (None, "caller"):
            raise ValueError("renderer stream_event_ownership must be 'caller' or None")
        if self.supports_device_output and self.stream_event_ownership is None:
            raise ValueError("device output requires caller stream_event_ownership")
        if self.supports_cuda_graph and not self.supports_device_output:
            raise ValueError("supports_cuda_graph requires supports_device_output")
        if len(set(self.torch_devices)) != len(self.torch_devices):
            raise ValueError(f"batch renderer Torch devices must be unique: {self.torch_devices}")
        for device in self.torch_devices:
            family, separator, index = device.partition(":")
            if family not in {"cpu", "cuda"} or (separator and not index.isdigit()):
                raise ValueError(f"invalid batch renderer Torch device declaration: {device!r}")
        if isinstance(self.camera_axes, (str, bytes)) or not isinstance(self.camera_axes, Sequence):
            raise TypeError("renderer camera_axes must be a sequence of axis conventions")
        axes: list[str] = []
        for value in self.camera_axes:
            try:
                axes.append(CameraAxes(value).value)
            except ValueError:
                raise ValueError(f"unknown camera axes convention: {value!r}") from None
        if len(set(axes)) != len(axes):
            raise ValueError(f"renderer camera_axes must be unique: {self.camera_axes}")
        object.__setattr__(self, "camera_axes", tuple(axes))
        if self.camera_chunking not in ("none", "fixed", "adaptive"):
            raise ValueError(
                "renderer camera_chunking must be 'none', 'fixed', or 'adaptive', "
                f"got {self.camera_chunking!r}"
            )
        min_depth = float(self.min_depth)
        if not np.isfinite(min_depth) or min_depth < 0.0:
            raise ValueError(
                f"renderer min_depth must be non-negative and finite, got {min_depth!r}"
            )
        object.__setattr__(self, "min_depth", min_depth)


def require_render_scene_support(
    capabilities: RendererCapabilities, scene: RenderSceneDescription
) -> None:
    """Fail closed when ``scene`` carries a feature the renderer does not declare."""
    if not isinstance(scene, RenderSceneDescription):
        raise TypeError("scene must be a RenderSceneDescription")
    unsupported = tuple(
        name
        for name, present, declared in (
            ("dynamic bodies", scene.has_dynamic_bodies, capabilities.supports_dynamic_bodies),
            ("primitives", scene.has_primitives, capabilities.supports_primitives),
            ("meshes", scene.has_meshes, capabilities.supports_meshes),
            ("planes", scene.has_plane, capabilities.supports_plane),
            ("transparency", scene.has_transparency, capabilities.supports_transparency),
        )
        if present and not declared
    )
    if unsupported:
        raise UnsupportedCapabilityError(
            f"render scene features {unsupported} are not declared by this renderer "
            f"({capabilities}); use a renderer plugin that supports them or project the "
            "scene without those features on the cold path"
        )


def require_camera_support(
    capabilities: RendererCapabilities, cameras: Sequence[CameraSpec]
) -> None:
    """Fail closed when a camera uses an undeclared axis convention or filter."""
    for camera in cameras:
        axes = CameraAxes(camera.axes).value
        if axes not in capabilities.camera_axes:
            raise UnsupportedCapabilityError(
                f"camera '{camera.name}' uses the {axes!r} axis convention, "
                f"which is not declared by this renderer ({capabilities.camera_axes}); use "
                "a renderer plugin that honors the convention"
            )
        if camera.has_filter and not capabilities.supports_camera_filter:
            raise UnsupportedCapabilityError(
                f"camera '{camera.name}' hides bodies or geoms, but per-camera filters are "
                "not declared by this renderer; use a renderer with supports_camera_filter"
            )


@dataclass(frozen=True)
class RenderOutputSpec:
    """Output format of one batch renderer, fixed at construction.

    The shape is ``(num_envs, num_cameras, height, width, 4)``. Channels are
    R, G, B in ``[0, 1]`` then z-depth in metres along the optical axis. The
    tensor profile stores ``float16`` in renderer-owned persistent buffers.
    """

    num_envs: int
    num_cameras: int
    height: int
    width: int

    CHANNELS: ClassVar[int] = 4
    TENSOR_DTYPE: ClassVar[str] = "float16"

    @property
    def shape(self) -> tuple[int, int, int, int, int]:
        """Full output shape including the trailing RGB-D channels."""
        return (self.num_envs, self.num_cameras, self.height, self.width, self.CHANNELS)


@dataclass(frozen=True)
class RenderResult:
    """One host RGB-D render result.

    ``rgbd`` is a ``(rows, num_cameras, height, width, 4)`` float32 array
    whose rows follow the selection order of the call. Channels are R, G, B
    in ``[0, 1]`` then z-depth in metres. The array is detached from the
    renderer; a later call does not overwrite it.
    """

    rgbd: np.ndarray

    def __post_init__(self) -> None:
        rgbd = np.asarray(self.rgbd)
        if rgbd.dtype != np.float32 or rgbd.ndim != 5 or rgbd.shape[-1] != 4:
            raise ValueError(
                f"render rgbd must be a float32 array of shape (rows, cameras, H, W, 4), "
                f"got {rgbd.dtype} {rgbd.shape}"
            )
        if not np.isfinite(rgbd).all():
            raise ValueError("render rgbd must be finite")

    @property
    def rgb(self) -> np.ndarray:
        """RGB channels in ``[0, 1]``."""
        return self.rgbd[..., :3]

    @property
    def depth(self) -> np.ndarray:
        """Z-depth in metres along the optical axis."""
        return self.rgbd[..., 3]


@dataclass(frozen=True)
class RenderTensorResult:
    """Persistent Torch views returned by the tensor-native render profile.

    ``rgbd`` is a renderer-owned ``(rows, num_cameras, height, width, 4)``
    ``float16`` view reused by the next :meth:`BatchRenderer.render_tensor`
    call with the same row count. Construction performs shape/type checks
    only; consumers copy it into a term-owned carrier before the next render.
    """

    rgbd: Any

    def __post_init__(self) -> None:
        shape = tuple(int(size) for size in self.rgbd.shape)
        if len(shape) != 5 or shape[-1] != 4:
            raise ValueError(
                f"render tensor rgbd must have shape (rows, cameras, H, W, 4), got {shape}"
            )
        if str(self.rgbd.dtype) != "torch.float16":
            raise TypeError(f"render tensor rgbd must have dtype float16, got {self.rgbd.dtype}")

    @property
    def rgb(self) -> Any:
        """RGB channels in ``[0, 1]`` as a view of ``rgbd``."""
        return self.rgbd[..., :3]

    @property
    def depth(self) -> Any:
        """Z-depth in metres along the optical axis as a view of ``rgbd``."""
        return self.rgbd[..., 3:4]


class BatchRenderer(abc.ABC):
    """Batched camera-render lifecycle: materialize, bind, render, close.

    The output shape ``(num_envs, num_cameras, height, width, 4)`` is fixed at
    construction. All public scene, camera, and host inputs and results are
    NumPy arrays; engine-native model, data, kernel, light-field, and
    device-pointer types must never appear on this interface.

    One materialized scene describes every environment. Static geoms are
    environment-local, dynamic bodies are posed in world space, and
    ``env_origins`` places each environment's frame in the world. Tensor
    results are views into implementation-owned buffers that the next render
    reuses; callers retaining results across calls must copy them.
    Implementations must not require unbounded per-call allocation.
    """

    renderer_type: str
    _render_capabilities = RendererCapabilities()

    @property
    @abc.abstractmethod
    def num_envs(self) -> int:
        """Fixed number of environment rows in the batch."""

    @property
    @abc.abstractmethod
    def num_cameras(self) -> int:
        """Fixed number of cameras rendered for every environment row."""

    @property
    @abc.abstractmethod
    def width(self) -> int:
        """Fixed image width in pixels."""

    @property
    @abc.abstractmethod
    def height(self) -> int:
        """Fixed image height in pixels."""

    @property
    def output_spec(self) -> RenderOutputSpec:
        """Return the fixed output format of this renderer."""
        return RenderOutputSpec(self.num_envs, self.num_cameras, self.height, self.width)

    def get_render_capabilities(self) -> RendererCapabilities:
        """Return the immutable capability declaration for this renderer."""
        return self._render_capabilities

    @abc.abstractmethod
    def materialize(self, scene: RenderSceneDescription) -> None:
        """Bind the visual scene on the cold path.

        A scene with a feature that is not declared by
        :meth:`get_render_capabilities` fails closed. After materialization
        every dynamic body pose is the identity until a pose update writes it.
        Materializing twice must fail.
        """

    def update_pose(
        self,
        body_pos: np.ndarray,
        body_quat: np.ndarray,
        env_ids: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        """Write world-space body poses for the selected environment rows.

        ``body_pos`` and ``body_quat`` are ``(rows, num_bodies, 3)`` and
        ``(rows, num_bodies, 4)`` with unit ``wxyz`` quaternions in the scene's
        dynamic-body order; ``rows`` is ``num_envs`` or ``len(env_ids)``.
        Renderers without ``supports_pose_sync`` keep this fail-closed default.
        """
        raise UnsupportedCapabilityError(
            f"{type(self).__name__} does not support pose updates after materialize "
            "(get_render_capabilities().supports_pose_sync is False); use a renderer "
            "plugin with pose sync"
        )

    def bind_pose_layout(self, body_names: Sequence[str]) -> None:
        """Bind the public dynamic-body name order on the cold path.

        ``body_names`` must equal the materialized scene's ``body_names`` and
        becomes the renderer's dynamic-body identity axis. The call only fixes
        the layout; Torch storage is attached later by
        :meth:`update_pose_tensor`. Renderers without
        ``supports_tensor_pose_sync`` keep this fail-closed default.
        """
        raise UnsupportedCapabilityError(
            f"{type(self).__name__} does not support tensor pose layouts "
            "(get_render_capabilities().supports_tensor_pose_sync is False); use a "
            "renderer plugin with the tensor render profile"
        )

    def update_pose_tensor(self, pose: RayPoseTensorView) -> None:
        """Alias one full-batch caller-owned Torch pose view without copying.

        The view must exactly match the layout bound by ``bind_pose_layout``,
        be float32 Torch tensors with shapes ``(num_envs, num_bodies, 3)`` and
        ``(num_envs, num_bodies, 4)`` on one accepted device, with positive
        non-overlapping strides and innermost stride one. Implementations must
        not silently materialize ``.contiguous()``, create a render-specific
        pose transfer, or synchronize the caller stream.
        """
        raise UnsupportedCapabilityError(
            f"{type(self).__name__} does not support tensor pose sync "
            "(get_render_capabilities().supports_tensor_pose_sync is False); use a "
            "renderer plugin with the tensor render profile"
        )

    @abc.abstractmethod
    def bind_cameras(self, cameras: Sequence[CameraSpec]) -> None:
        """Bind exactly ``num_cameras`` cameras on the cold path.

        Every camera must share the renderer's resolution, use a declared axis
        convention, and name only bodies of the materialized scene. Mount and
        filter names resolve here, once; a render never resolves a name.
        Binding again replaces the previous camera set.
        """

    @abc.abstractmethod
    def render(
        self,
        env_ids: Sequence[int] | np.ndarray | None = None,
        env_origins: np.ndarray | None = None,
    ) -> RenderResult:
        """Render the bound cameras for the selected rows to a host result.

        ``env_origins`` is a ``(num_envs, 3)`` array of environment-frame
        origins in world space, or ``None`` for zero origins. ``env_ids``
        selects a validated subset of rows; result rows follow the selection
        order. Renderers without ``supports_host_readback`` raise
        :class:`UnsupportedCapabilityError` here.
        """

    def render_tensor(
        self,
        env_origins: Any | None = None,
        env_ids: Any | None = None,
    ) -> RenderTensorResult:
        """Render on the bound device and return persistent Torch views.

        ``env_origins`` is a contiguous ``(num_envs, 3)`` float32 Torch tensor
        on the bound device, or ``None`` for zero origins, and ``env_ids`` is
        a contiguous one-dimensional int64 Torch tensor. The renderer launches
        on the caller's current stream, performs no host readback or implicit
        synchronization, and returns views whose contents are valid only while
        the caller's subsequent stream operations preserve that order.
        Renderers without ``supports_device_output`` raise
        :class:`UnsupportedCapabilityError` here.
        """
        raise UnsupportedCapabilityError(
            f"{type(self).__name__} does not support tensor rendering "
            "(get_render_capabilities().supports_device_output is False); use the host "
            "render path or a tensor-capable renderer plugin"
        )

    def rebuild(self, scene: RenderSceneDescription) -> None:
        """Replace the materialized scene on the cold path.

        Topology, sizes, and mesh assets change only here. The replacement
        invalidates the pose layout, the bound cameras, and every previously
        returned result view; the caller binds both again before rendering.
        Renderers without ``supports_rebuild`` keep this fail-closed default.
        """
        raise UnsupportedCapabilityError(
            f"{type(self).__name__} does not support rebuild "
            "(get_render_capabilities().supports_rebuild is False); close it and "
            "materialize a new renderer"
        )

    @abc.abstractmethod
    def close(self) -> None:
        """Release renderer resources; idempotent. Later calls must fail."""

    def _require_scene_support(self, scene: RenderSceneDescription) -> RenderSceneDescription:
        """Fail closed on an undeclared scene feature and check the type."""
        if not isinstance(scene, RenderSceneDescription):
            raise TypeError("scene must be a RenderSceneDescription")
        require_render_scene_support(self._render_capabilities, scene)
        return scene

    def _check_camera_binding(self, cameras: Sequence[CameraSpec]) -> tuple[CameraSpec, ...]:
        """Validate a camera set against the fixed shape and declared features."""
        if isinstance(cameras, (str, bytes)) or not isinstance(cameras, Sequence):
            raise TypeError("cameras must be a sequence of CameraSpec values")
        specs = tuple(cameras)
        if any(not isinstance(spec, CameraSpec) for spec in specs):
            raise TypeError("cameras must contain CameraSpec values")
        if len(specs) != self.num_cameras:
            raise ValueError(
                f"must bind exactly {self.num_cameras} cameras, got {len(specs)}"
            )
        names = tuple(spec.name for spec in specs)
        if len(set(names)) != len(names):
            raise ValueError(f"camera names must be unique: {names}")
        for spec in specs:
            if (spec.width, spec.height) != (self.width, self.height):
                raise ValueError(
                    f"camera '{spec.name}' requests {spec.width}x{spec.height}, but the "
                    f"renderer is bound to {self.width}x{self.height}"
                )
        require_camera_support(self._render_capabilities, specs)
        return specs

    def _resolve_selected_rows(self, env_ids: Sequence[int] | np.ndarray | None) -> np.ndarray:
        """Validate an environment selection against the fixed batch."""
        return selected_state_rows(env_ids, self.num_envs)

    def _resolve_env_origins(
        self, env_origins: np.ndarray | None, rows: np.ndarray
    ) -> np.ndarray:
        """Validate a full-batch origin array and return the selected rows."""
        if env_origins is None:
            return np.zeros((rows.size, 3), dtype=np.float64)
        origins = np.asarray(env_origins, dtype=np.float64)
        if origins.shape != (self.num_envs, 3):
            raise ValueError(
                f"env_origins must have shape ({self.num_envs}, 3), got {origins.shape}"
            )
        if not np.isfinite(origins).all():
            raise ValueError("env_origins must be finite")
        return np.array(origins[rows], dtype=np.float64, copy=True)


@dataclass(frozen=True, slots=True)
class BatchRendererSpec:
    """Declared package identity of one batch renderer plugin."""

    name: str
    package: str
    status: str


# ``spatialrt`` is the declared identity of the SpatialRT-backed renderer, a
# separately distributed plugin package exposing
# ``create_batch_renderer(num_envs=..., num_cameras=..., width=..., height=...,
# **kwargs) -> BatchRenderer``. Its status is ``planned`` until that package is
# released; the factory then dispatches it lazily and fails closed with an
# actionable dependency diagnostic when the package or entry point is missing.
BATCH_RENDERER_SPECS: tuple[BatchRendererSpec, ...] = (
    BatchRendererSpec("spatialrt", "spatialrt", "planned"),
)


def batch_renderer_spec(name: str) -> BatchRendererSpec:
    """Return one declared batch renderer identity or raise a stable ``KeyError``."""
    for spec in BATCH_RENDERER_SPECS:
        if spec.name == name:
            return spec
    raise KeyError(f"unknown UniSim batch renderer: {name!r}")


__all__ = [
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
    "batch_renderer_spec",
    "camera_axes_vectors",
    "require_camera_support",
    "require_render_scene_support",
]
