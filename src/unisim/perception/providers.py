"""Provider roles behind the perception plugin contracts.

The ray-query and batch-render contracts define what a perception plugin
consumes: a detached scene on the cold path and a caller-owned pose view on
the hot path. This module names the backend roles that produce those inputs
and makes them negotiable before a call fails closed:

- :class:`RayCollisionProvider` projects the collision scene, its mesh and
  heightfield assets, per-row geometry, and site frames;
- :class:`RenderSceneProvider` projects the visual scene and its cameras;
- :class:`BodyPoseProvider` binds :class:`BodyPoseSource`, the minimal
  body-pose plane both plugins consume;
- :class:`TrackedBodyStateProvider` returns the richer tracked-body state.

The roles are typing protocols over the ``SimBackend`` methods: a backend
keeps one implementation surface, and
:meth:`~unisim.backend.base.SimBackend.get_perception_capabilities` declares
which projections it serves as ``perception.*`` capability features. The
module imports no engine SDK and no Torch.
"""

from __future__ import annotations

import abc
from collections.abc import Mapping, Sequence
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol

from unisim.capabilities import CapabilityDeclaration, CapabilityReport, SupportLevel
from unisim.errors import UnsupportedCapabilityError

from .descriptors import PoseTensorView, unique_names

if TYPE_CHECKING:
    from unisim.backend.base import HostBridgeTransferPlan, TrackedBodyStateViews

    from .batch_render import CameraSpec, RenderSceneDescription
    from .descriptors import SiteFrameDescription
    from .ray_query import RayCollisionDescription, RayGeometryState, RaySceneDescription


class PoseTransfer(Enum):
    """How a bound body-pose source publishes its view.

    ``ALIASED`` is a device-resident source: its view aliases backend-owned
    tensor storage and a read performs no host transfer. ``PACKED_PACKET`` is
    a host-bridge source: a read of a source that owns its packet is one
    public packed host-bridge transfer of the pose block. A source never hides
    a transfer: it declares one of the two values and counts what it does in
    ``transfer_stats``.
    """

    ALIASED = "aliased"
    PACKED_PACKET = "packed_packet"


class BodyPoseSource(abc.ABC):
    """One persistent, pose-only read of named public bodies.

    A backend binds a source once on the cold path through
    :meth:`~unisim.backend.base.SimBackend.bind_body_pose` and every later
    ``pose_view()`` reads it. The view holds ``pos_w`` of shape
    ``(num_envs, num_bodies, 3)`` and unit ``wxyz`` ``quat_w`` of shape
    ``(num_envs, num_bodies, 4)``, float32 on one declared device with
    positive non-overlapping strides and innermost stride one, which is the
    profile every ray caster and batch renderer accepts.

    The body axis is the bound ``body_names`` order; selection, reordering,
    and missing bodies are resolved at bind time, never on a read. Storage is
    stable: each read returns a view of the same tensors. A view is
    authoritative for the latest completed step or reset, and refreshing it is
    the backend's work, so a caller never steps physics to obtain a current
    pose. Views are read-only and stay valid until :meth:`close` or the
    backend closes.
    """

    def __init__(self, body_names: Sequence[str], *, num_envs: int) -> None:
        self.body_names = unique_names(body_names, "body pose source", "body_names")
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs <= 0:
            raise ValueError("body pose source num_envs must be a positive integer")
        self.num_envs = num_envs

    @property
    @abc.abstractmethod
    def device(self) -> Any:
        """Return the Torch device of every published view."""

    @property
    @abc.abstractmethod
    def transfer(self) -> PoseTransfer:
        """Return how this source publishes its view."""

    @property
    @abc.abstractmethod
    def transfer_stats(self) -> Mapping[str, int]:
        """Return the cumulative transfer, synchronization, and read counters."""

    @abc.abstractmethod
    def pose_view(self) -> PoseTensorView:
        """Return the authoritative pose view of the latest completed physics boundary."""

    @abc.abstractmethod
    def close(self) -> None:
        """Release the source; idempotent, and later reads fail."""


class BodyPoseProvider(Protocol):
    """Backend role that binds the minimal body-pose plane."""

    def bind_body_pose(
        self,
        body_names: Sequence[str] | None = None,
        *,
        device: Any | None = None,
        packet: HostBridgeTransferPlan | None = None,
    ) -> BodyPoseSource:
        """Bind one persistent pose-only read of the named public bodies."""
        ...

    def get_perception_capabilities(self, *, profile: str = "default") -> CapabilityReport:
        """Return the ``perception.*`` projections this backend serves."""
        ...


class RenderSceneProvider(Protocol):
    """Backend role that projects the visual scene and its cameras."""

    def get_render_scene_description(
        self,
        *,
        visual_groups: Sequence[int] = (0, 1, 2),
        textures: str = "reject",
    ) -> RenderSceneDescription:
        """Return the detached canonical visual scene of the backend."""
        ...

    def get_render_cameras(
        self,
        camera_names: Sequence[str],
        *,
        width: int,
        height: int,
        far: float = 50.0,
    ) -> tuple[CameraSpec, ...]:
        """Return detached public specs for named fixed cameras."""
        ...


class RayCollisionProvider(Protocol):
    """Backend role that projects the collision scene and its per-row geometry."""

    def get_ray_scene_description(
        self, body_names: Sequence[str] | None = None
    ) -> RaySceneDescription:
        """Return a detached ray-query descriptor and public body identity."""
        ...

    def get_ray_collision_description(
        self, body_names: Sequence[str] | None = None
    ) -> RayCollisionDescription:
        """Return detached collision geometry, identity, tags, and mesh topology."""
        ...

    def get_ray_geometry_state(self, body_names: Sequence[str] | None = None) -> RayGeometryState:
        """Return current per-row geometry aligned to the ray collision axis."""
        ...

    def get_ray_site_frames(self, site_names: Sequence[str]) -> tuple[SiteFrameDescription, ...]:
        """Return detached site-to-body transforms for ray sensor frames."""
        ...


class TrackedBodyStateProvider(Protocol):
    """Backend role that returns tracked-body state with world-frame velocities."""

    def get_tracked_body_views(
        self,
        body_names: Sequence[str] | None = None,
        device: Any | None = None,
    ) -> TrackedBodyStateViews:
        """Return all tracked-body fields in one public backend read."""
        ...


#: Prefix of every perception feature key in a :class:`CapabilityReport`.
PERCEPTION_FEATURE_PREFIX = "perception."

#: ``perception.*`` features and the ``SimBackend`` method that serves each.
#: A feature is served when its method is implemented and no instance limit
#: names it, so a declaration cannot drift from the public surface.
PERCEPTION_FEATURES: tuple[tuple[str, str], ...] = (
    ("ray_scene", "get_ray_scene_description"),
    ("ray_collision", "get_ray_collision_description"),
    ("ray_collision.mesh", "get_ray_collision_description"),
    ("ray_collision.heightfield", "get_ray_collision_description"),
    ("ray_geometry_state", "get_ray_geometry_state"),
    ("ray_site_frames", "get_ray_site_frames"),
    ("render_scene", "get_render_scene_description"),
    ("render_cameras", "get_render_cameras"),
    ("body_pose", "bind_body_pose"),
    ("body_pose.static_bodies", "bind_body_pose"),
    ("body_pose.transfer", "bind_body_pose"),
)

PERCEPTION_FEATURE_NAMES: frozenset[str] = frozenset(feature for feature, _ in PERCEPTION_FEATURES)

_SERVED = (SupportLevel.EXACT, SupportLevel.APPROXIMATE)


def perception_declarations(
    *, served: Sequence[str], reasons: Mapping[str, str]
) -> tuple[CapabilityDeclaration, ...]:
    """Build the ``perception.*`` declarations of one backend.

    ``served`` names the features of :data:`PERCEPTION_FEATURES` the backend
    serves and ``reasons`` explains each one: how a served feature is served,
    or why an unserved one fails closed. An unserved feature without a reason
    reports ``unknown`` rather than ``unsupported``, so a caller can tell a
    missing explanation from a declared gap.
    """
    declarations: list[CapabilityDeclaration] = []
    for feature, _method in PERCEPTION_FEATURES:
        key = PERCEPTION_FEATURE_PREFIX + feature
        reason = reasons.get(feature)
        if feature in served:
            declarations.append(CapabilityDeclaration(key, SupportLevel.EXACT, reason or "served"))
        else:
            declarations.append(
                CapabilityDeclaration(
                    key,
                    SupportLevel.UNSUPPORTED if reason else SupportLevel.UNKNOWN,
                    reason or "No reason recorded for an unserved perception feature",
                )
            )
    return tuple(declarations)


def require_perception_support(capabilities: CapabilityReport, *features: str) -> None:
    """Fail closed when ``capabilities`` does not serve every requested feature.

    ``features`` are :data:`PERCEPTION_FEATURES` names without the
    ``perception.`` prefix, such as ``"ray_collision"`` or
    ``"body_pose.static_bodies"``. The report may come from the SDK-free
    inventory, from ``SimBackend.get_perception_capabilities()``, or from
    ``SimBackend.get_capabilities()``. An unserved feature raises
    :class:`~unisim.errors.UnsupportedCapabilityError` naming every missing
    feature with the reason its declaration recorded.
    """
    if not features:
        raise ValueError("require at least one perception feature")
    unsupported = []
    for feature in features:
        if not isinstance(feature, str) or not feature:
            raise TypeError("perception features must be non-empty strings")
        if feature not in PERCEPTION_FEATURE_NAMES:
            raise KeyError(f"unknown perception feature: {feature!r}")
        declaration = capabilities.get(PERCEPTION_FEATURE_PREFIX + feature)
        if declaration.support not in _SERVED:
            unsupported.append(f"{feature} ({declaration.support.value}: {declaration.reason})")
    if unsupported:
        raise UnsupportedCapabilityError(
            f"{capabilities.scope.adapter} does not serve the requested perception features: "
            f"{'; '.join(unsupported)}; query get_perception_capabilities() before binding "
            "perception plugins and pick a backend profile that declares them"
        )


def shared_pose_axis(
    render_scene: RenderSceneDescription, ray_scene: RaySceneDescription
) -> tuple[str, ...]:
    """Return the one body axis that feeds a render scene and a ray scene.

    The render movers come first in their scene order, so the render layout
    is a zero-copy prefix of a pose view bound on this axis, and every other
    ray body follows in ray order. Project the ray scene with this axis as
    ``body_names`` so that its layout is the whole view.
    """
    movers = tuple(render_scene.body_names)
    return (*movers, *(name for name in ray_scene.body_names if name not in set(movers)))


__all__ = [
    "PERCEPTION_FEATURES",
    "PERCEPTION_FEATURE_NAMES",
    "PERCEPTION_FEATURE_PREFIX",
    "BodyPoseProvider",
    "BodyPoseSource",
    "PoseTransfer",
    "RayCollisionProvider",
    "RenderSceneProvider",
    "TrackedBodyStateProvider",
    "perception_declarations",
    "require_perception_support",
    "shared_pose_axis",
]
