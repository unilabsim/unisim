# ADR: Backend-Neutral Batch Render Contract

[English](adr-batch-render.md) | [中文](../zh/adr-batch-render.md)

## Status

Accepted for the 2.x batch-render contract (#614, work package A). The decisions below are the ones #614 left for maintainer confirmation; merging this ADR confirms them.

## Context

Robot learning needs camera observations from batched simulation, but UniSim had no public description of what a camera sees. `RayCollisionDescription` covers collision geometry only, so it cannot say which geoms are visible, which meshes are visual-only, or what color they have. The playback model can supply canonical visual assets on the cold path, but it does not reflect reset-time model randomization, and a renderer built from it would silently keep showing authored geometry after physics had changed. SpatialRT renders one canonical light-field background plus one shared dynamic mesh topology, so it cannot express per-environment scenes either.

The ray-query plugin contract already established the lifecycle this work needs: a fixed batch shape, cold materialize and rebuild, a named pose layout, persistent outputs, caller-owned streams, and fail-closed capability negotiation.

## Decision

### One canonical scene, split into static and dynamic geometry

`RenderSceneDescription` is a detached structure-of-arrays description of the visual scene, separate from the collision descriptor. One scene describes every environment. A geom owned by body `-1` is static and baked into the environment-local frame of a renderer's background; every other geom belongs to a dynamic body that a renderer groups into a dynamic registry and poses from public body poses. `env_origins` places the frame of each environment in the world.

MuJoCo-family backends project the scene from the playback model on the cold path and fail closed when one scene cannot describe every environment, so per-environment fixed variants and generated terrain are rejected. Visual domain randomization is unsupported and enforced where it changes a pixel: `geom_size` is the only reset term that changes rendered geometry, so the backend pins the authored sizes of the geoms that are both rendered and simulated and leaves collision-only geoms randomizable.

Mesh assets are the shared `MeshDescription`; the contract introduces no second mesh type.

### Shared cores and neutral names, cut without aliases

The batch-render contract is built on the ray-query contract instead of copying it. The descriptors both contracts consume — the geometry kinds, the mesh asset, the pose tensor view, and the site frame — live in `unisim.perception.descriptors` under neutral names (`GeomType`, `geom_type`, `MeshDescription`, `PoseTensorView`, `SiteFrameDescription`), the table validation of both scene descriptions is one implementation, the tensor-profile rules and the Torch device-label grammar are one implementation in `unisim.utils.tensor_profile`, the plugin manifest record is one implementation in `unisim.manifest` and the dispatch one in `unisim.factory`, both reference implementations share one pose source in `unisim.perception.fake_tensor`, and both MuJoCo-family projections read a model through `unisim.backend.mujoco_projection`.

The rename is a hard cut without aliases, as the removal policy allows at a release boundary: an alias would leave two names for one type and move the migration to every consumer's convenience instead of one release. UniLab migrates its consumers of the two renamed types in the release that adopts this version.

Duplicating the MuJoCo projection had a concrete cost. The ray-collision projection sliced the compiled face table with a flat range and could not project a model with more than one mesh asset, while the render projection read the same table correctly. One reader removes that class of divergence.

### Cameras are bound on the cold path

The #614 sketch passed `cameras` to `render_tensor()` on the hot path. `CameraSpec` names a mount body, an optional mount site, and hidden bodies and geoms by name, so resolving it per call would put name resolution on the hot path and break the step- and reset-time invariant. `bind_cameras()` therefore resolves the camera set once and renders use the bound set, while the output shape stays fixed at `(num_envs, num_cameras, height, width, 4)`.

A MuJoCo camera is an OpenGL frame that looks along `-Z` with `+Y` up. The contract keeps only this `opengl` convention so camera semantics have one canonical definition.

### Persistent outputs, caller-owned poses and streams

The tensor profile follows the ray tensor lifecycle. `update_pose_tensor()` aliases one caller-owned pose view and never copies, `render_tensor()` launches on the caller's current stream without host readback or implicit synchronization, and its result is a `float16` view into a renderer-owned buffer that the next render with the same row count reuses. A consumer that keeps a result copies it. Device-only renderers need not implement NumPy pose writes or host readback; those host capabilities are independent of the tensor profile. `supports_variants` and `supports_dynamic_geometry` are reserved and must stay `False`: topology changes go through `rebuild()`, and this revision has no per-environment scene axis.

### A declared plugin identity is not a released plugin

`BATCH_RENDERER_SPECS` declares `uniraster` with the status `planned`. The base package documents and dispatches the plugin boundary, but it does not claim that a renderer exists before its package is released and validated. The status becomes `available` in the UniSim change that accepts the plugin.

## Consequences

Consumers can bind a batch renderer from public descriptors without an engine model, and plugin authors get a conformance check that compares depth and surface identity against analytic ground truth. A single canonical scene keeps the first revision honest: anything per-environment fails closed instead of rendering authored geometry.

The contract is deliberately narrow. Textured and physically based materials, transparency beyond an alpha channel, deformation, per-environment variants, and runtime geometry transport remain out of scope. The reference renderer runs on the CPU and its RGB shading is illustrative only, so performance, CUDA Graph capture, and visual fidelity are acceptance items of the UniRaster plugin and not of this contract. UniLab owns the read-plan and observation consumer.

## Related decisions

- [Ray tensor lifecycle ADR](adr-ray-tensor-lifecycle.md) defines pose ownership, caller streams, and persistent tensor outputs, which this contract follows.
- [Perception-ready ray geometry ADR](adr-ray-perception-queries.md) defines the mesh description and tag conventions this contract reuses.
- [Batch-render plugin contract](batch-render.md) documents the public surface.
