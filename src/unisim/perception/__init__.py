"""Backend-neutral perception plugin contracts and their NumPy references.

The ray-query and batch-render contracts are built on shared cores rather than
on a copy of one another: ``descriptors`` holds the geometry and pose
descriptors and the scene-table validation both contracts consume,
``ray_query`` and ``batch_render`` the two plugin contracts with their
manifests, and the ``fake_*`` modules the in-package NumPy reference
implementations, which share one pose source and one CPU tensor validation.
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
from .descriptors import (
    GeomType,
    MeshDescription,
    PoseTensorView,
    SiteFrameDescription,
    geom_type,
)
from .fake_ray import FakeRayCaster
from .fake_render import FakeBatchRenderer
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
    "CameraSpec",
    "FakeBatchRenderer",
    "FakeRayCaster",
    "GeomType",
    "MeshDescription",
    "PoseTensorView",
    "RAY_CASTER_SPECS",
    "RayCaster",
    "RayCasterCapabilities",
    "RayCollisionDescription",
    "RayGeometryState",
    "RayGeometryTensorView",
    "RaySceneDescription",
    "RayTraceFilter",
    "RayTraceOutputs",
    "RayTraceTensorResult",
    "RenderOutputSpec",
    "RenderSceneDescription",
    "RenderTensorResult",
    "RendererCapabilities",
    "SiteFrameDescription",
    "TactileContactBatch",
    "TactileFieldSpec",
    "TactileSceneDescription",
    "TactileSensor",
    "TactileSensorCapabilities",
    "batch_renderer_spec",
    "geom_type",
    "ray_caster_spec",
    "require_camera_support",
    "require_ray_trace_outputs",
    "require_ray_trace_query",
    "require_render_scene_support",
]
