"""Backend-neutral perception plugin contracts and their NumPy references.

The ray-query and batch-render contracts are built on shared cores rather than
on a copy of one another: ``descriptors`` holds the geometry and pose
descriptors and the scene-table validation both contracts consume,
``ray_query`` and ``batch_render`` the two plugin contracts with their
manifests, ``providers`` the backend roles that produce what the contracts
consume and the negotiation of those roles, ``contract_scene`` the canonical scene
and frozen inputs every conformance run shares, ``stack`` the reference consumer
that binds both plugins to one backend, and the ``fake_*`` modules the
in-package NumPy reference implementations, which share one pose source and
one CPU tensor validation.
"""

from __future__ import annotations

from .batch_render import (
    BATCH_RENDERER_SPECS,
    BatchRenderer,
    CameraSpec,
    RendererCapabilities,
    RenderOutputSpec,
    RenderSceneDescription,
    RenderTensorResult,
    batch_renderer_spec,
    require_camera_support,
    require_render_scene_support,
)
from .contract_scene import (
    CONTRACT_BODIES,
    CONTRACT_CAMERAS,
    CONTRACT_QPOS,
    CONTRACT_RENDER_BODIES,
    CONTRACT_SCENE_XML,
    contract_pose,
    contract_ray_collision_description,
    contract_ray_scene_description,
    contract_render_cameras,
    contract_render_scene_description,
    contract_site_frames,
)
from .descriptors import (
    GeomType,
    MeshDescription,
    PoseTensorView,
    SiteFrameDescription,
    geom_type,
)
from .fake_ray import FakeRayCaster
from .fake_render import FakeBatchRenderer
from .providers import (
    PERCEPTION_FEATURE_NAMES,
    PERCEPTION_FEATURE_PREFIX,
    PERCEPTION_FEATURES,
    BodyPoseProvider,
    BodyPoseSource,
    PoseTransfer,
    RayCollisionProvider,
    RenderSceneProvider,
    TrackedBodyStateProvider,
    perception_declarations,
    require_perception_support,
    shared_pose_axis,
)
from .ray_query import (
    RAY_CASTER_SPECS,
    RayCaster,
    RayCasterCapabilities,
    RayCollisionDescription,
    RayGeometryState,
    RayGeometryTensorView,
    RaySceneDescription,
    RayTraceFilter,
    RayTraceOutputs,
    RayTraceTensorResult,
    ray_caster_spec,
    require_ray_trace_outputs,
    require_ray_trace_query,
)
from .stack import PerceptionStack, RayCasterFactory, RendererFactory
from .tactile import (
    TactileContactBatch,
    TactileFieldSpec,
    TactileSceneDescription,
    TactileSensor,
    TactileSensorCapabilities,
)

__all__ = [
    "BATCH_RENDERER_SPECS",
    "BatchRenderer",
    "BodyPoseProvider",
    "BodyPoseSource",
    "CONTRACT_BODIES",
    "CONTRACT_CAMERAS",
    "CONTRACT_QPOS",
    "CONTRACT_RENDER_BODIES",
    "CONTRACT_SCENE_XML",
    "CameraSpec",
    "FakeBatchRenderer",
    "FakeRayCaster",
    "GeomType",
    "MeshDescription",
    "PERCEPTION_FEATURES",
    "PERCEPTION_FEATURE_NAMES",
    "PERCEPTION_FEATURE_PREFIX",
    "PerceptionStack",
    "RayCasterFactory",
    "PoseTensorView",
    "PoseTransfer",
    "RAY_CASTER_SPECS",
    "RayCaster",
    "RayCasterCapabilities",
    "RayCollisionDescription",
    "RayCollisionProvider",
    "RayGeometryState",
    "RayGeometryTensorView",
    "RaySceneDescription",
    "RayTraceFilter",
    "RayTraceOutputs",
    "RayTraceTensorResult",
    "RenderOutputSpec",
    "RenderSceneDescription",
    "RenderSceneProvider",
    "RenderTensorResult",
    "RendererCapabilities",
    "RendererFactory",
    "SiteFrameDescription",
    "TactileContactBatch",
    "TactileFieldSpec",
    "TactileSceneDescription",
    "TactileSensor",
    "TactileSensorCapabilities",
    "TrackedBodyStateProvider",
    "batch_renderer_spec",
    "contract_pose",
    "contract_ray_collision_description",
    "contract_ray_scene_description",
    "contract_render_cameras",
    "contract_render_scene_description",
    "contract_site_frames",
    "geom_type",
    "perception_declarations",
    "ray_caster_spec",
    "require_camera_support",
    "require_perception_support",
    "require_ray_trace_outputs",
    "require_ray_trace_query",
    "require_render_scene_support",
    "shared_pose_axis",
]
