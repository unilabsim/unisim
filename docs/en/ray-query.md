# Ray-Query Plugin Contract

[English](ray-query.md) | [中文](../zh/ray-query.md)

UniSim defines a backend-neutral, tensor-only ray-query plugin contract. Ray casters such as the separately distributed `uniray` package serve batched queries without exposing engine-private types or adding a NumPy host runtime.

## Public surface

All names are exported lazily-safe from the `unisim` package root. The lifecycle lives in `unisim.perception.ray_query`; shared descriptors live in `unisim.perception.descriptors`:

- `RayCaster` — `materialize(scene)` → pose/geometry update → `trace_tensor()` → `close()`.
- `RaySceneDescription` — the detached structure-of-arrays scene consumed on the cold path.
- `RayCollisionDescription` / `MeshDescription` — detached mesh topology,
geom/mesh identity, semantic tags, and body ancestry.
- `RayCasterCapabilities` — the fine-grained capability declaration.
- `RayTraceOutputs` / `RayTraceTensorResult` — per-call output requests and
persistent caster-owned Torch result views.
- `RayTraceFilter` — the immutable static geom/body/tag filter request.
- `PoseTensorView` / `RayGeometryTensorView` — caller-owned Torch pose and
geometry inputs.
- `RayGeometryState` — a detached cold-path geometry descriptor used to build
tensor views, not a runtime host-update interface.
- `GeomType` / `geom_type(...)` — primitive geometry kinds and the fail-closed
native MuJoCo geom-code/name mapping.
- `require_ray_trace_outputs(...)` / `require_ray_trace_query(...)` — fail-closed
output and rich-query negotiation.
- `RAY_CASTER_SPECS` / `ray_caster_spec(...)` — the plugin manifest.
- `create_ray_caster(...)` — lazy factory dispatch.
- `FakeRayCaster` — the analytic CPU reference with a Torch transport profile.
- `assert_ray_caster_conformance(...)` — reusable tensor lifecycle checks.

## Type boundary

Cold-path scenes and descriptors are NumPy arrays. Runtime poses, geometry, rays, and results are Torch tensors on the caster's declared device. `mujoco.MjModel`/`mujoco.MjData`, Warp arrays, CUDA pointers, streams, events, and other backend-private types never appear in signatures or results. Importing `unisim` imports no engine SDK or Torch; plugins and tensor methods load them lazily. There is no NumPy pose update, host ray input, host result container, or host readback interface.

## Scene and collision description

`RaySceneDescription` carries `geom_types`, `geom_sizes` `(n, 3)`, `geom_local_pos` `(n, 3)`, `geom_local_quat` `(n, 4)` unit `wxyz`, and `geom_body_ids` `(n,)`, plus explicit `num_bodies`. `body_names` is the public body axis; anonymous MuJoCo-family bodies receive stable `body_<i>` aliases. Optional body-name selection reorders that axis and remaps geom body IDs. Geoms use their owning body's local frame and MuJoCo-style primitive sizes. All arrays are validated, detached, and write-protected.

MuJoCo-family backends expose the scene through `SimBackend.get_ray_scene_description(body_names=None)` and map native codes through `geom_type`. Only geoms with non-zero `contype` or `conaffinity` are projected. Model and asset parsing is cold-path work; the ray hot path never parses a model or refreshes a descriptor. Motrix reads its compiled `SceneModel` through the same projection: planes, primitives, and heightfields are served, and meshes, SDF geoms, and per-row variant geometry fail closed at the capability layer. Every backend declares what it serves through `SimBackend.get_perception_capabilities()`; see the [perception co-design](perception-codesign.md).

`SimBackend.get_ray_collision_description(body_names=None)` returns the companion `RayCollisionDescription`, with `geom_names`, source-qualified `geom_tags`, deduplicated `MeshDescription` assets, `geom_mesh_ids`, and optional acyclic `body_parent_ids`. Geom instances and mesh assets have separate identities, stable only within one descriptor/materialization lifecycle. Rebuild invalidates old identities. Portable callers pass this companion as `collision=...` and materialize `collision.scene`; no backend-specific builder is required.

## Lifecycle

1. `create_ray_caster(name, num_envs=..., num_rays=...)` fixes the batch shape before importing a plugin. `materialize(collision.scene)` binds the immutable scene and identity poses. Materializing twice fails. 2. `bind_pose_layout(body_names)` resolves the immutable body order exactly once and must equal `scene.body_names`. 3. `update_pose_tensor(PoseTensorView)` aliases caller-owned float32 `(E, B, 3)` positions and `(E, B, 4)` `wxyz` quaternions on a declared device. Packed-strided views are accepted when their innermost stride is one and strides are positive and non-overlapping. `update_geometry_tensor()` applies the same ownership rule to geometry views. Pass `refit=False` to defer acceleration-structure refit until a following `update_pose_tensor()` call; the default `refit=True` preserves immediate geometry-to-trace synchronization. 4. `trace_tensor(ray_origins, ray_directions, max_distance, env_ids=None, outputs=None, min_distance=0.0, ray_filter=None)` returns persistent Torch views on the caller's current stream. 5. `close()` releases resources idempotently; later queries fail.

The caster aliases pose storage rather than copying it and performs any quaternion-component conversion inside its kernels. Scene replacement is a rebuild, not a mutation.

## Trace semantics

Rays are world-space with unit directions. A shared `(num_rays, 3)` batch is broadcast over selected rows; a per-environment `(rows, num_rays, 3)` batch requires `supports_per_env_rays`. Inputs are contiguous float32 tensors on a declared device, and `env_ids` is a contiguous one-dimensional int64 tensor. `max_distance` is positive and finite. Misses report exactly `max_distance` with `hit == False`; selected result rows follow selection order.

Result tensors may be views into implementation-owned buffers reused by the next `trace_tensor` call with the same profile. Consumers copy results that must outlive that call. Finiteness and output-ID diagnostics use device-side validation or explicit debug reads rather than forcing a hot-path synchronization.

`min_distance` is inclusive and `max_distance` is exclusive: `min_distance <= distance < max_distance`, and the lower bound must be strictly smaller. A zero-distance hit is valid when `min_distance == 0`. Filtered or closer candidates are normal misses. Equal-distance hits use the smaller public geom index.

`RayTraceFilter` is immutable and shared by every environment and ray in one call. Allowlists and ancestor/body exclusions combine with AND semantics. Ancestor exclusion requires `body_parent_ids`; unknown identities fail closed. An empty `RayTraceFilter()` is an explicit no-op.

Mesh hits use geometric face normals, not smooth normals. Primitive hits use side/cap normals. The caster transforms normals to world space and flips them when their dot product with the ray is positive; an exactly zero dot product leaves the finite normal unchanged. Degenerate mesh triangles are rejected. At exact shared mesh edges, adjacent faces may expose different normals; distance and geom identity remain deterministic.

## Capabilities

`RayCasterCapabilities` declares:

- `supports_per_env_rays` — the 3-D per-environment ray profile.
- `supports_tensor_pose_sync` / `supports_tensor_geometry_sync` /
`supports_tensor_rays` — the tensor pose, geometry, and trace lifecycle.
- `supports_device_output` — persistent caster-owned Torch result buffers.
- `torch_devices` — accepted Torch device families or exact CUDA indices.
- `stream_event_ownership` — ordering policy; currently `caller` only.
- `supports_hit_point`, `supports_tensor_normal`, `supports_geom_id`,
`supports_body_id` — optional result fields.
- `supports_static_filter` / `supports_min_distance` — static filtering and the
inclusive lower distance bound.

Undeclared requests raise `UnsupportedCapabilityError`. Device output requires the complete tensor profile and caller stream ownership. A caster declaring `cpu` only rejects CUDA tensors, and vice versa, without copying them.

| Capability | Fake | `uniray` |
| --- | --- | --- |
| Tensor pose sync | CPU | CPU/CUDA as declared by the instance |
| Tensor rays | CPU | shared and per-environment |
| Persistent Torch output | CPU | caster-owned reusable views |
| Stream ownership | caller | caller |
| Hit point / geom ID / body ID | tensor | tensor |
| Normal | tensor | tensor |
| Static filter / minimum distance | tensor | tensor |
| Mesh / hfield | public descriptor + reference intersection | supported by the current profile; hfields are cold-path triangulated meshes |

## Reference and discovery

`FakeRayCaster` implements analytic primitive and triangle-mesh intersection in NumPy on the CPU and exposes results through the Torch transport profile. Its pose and CPU tensor validation are shared with `FakeBatchRenderer` through `unisim.perception.fake_tensor`. `assert_ray_caster_conformance(caster)` checks lifecycle ordering, analytic distances, rich queries, both ray profiles, selected rows, persistent outputs, and fail-closed rejection.

`RAY_CASTER_SPECS` declares `uniray` as an available `PluginSpec`. A plugin exposes `create_ray_caster(num_envs=..., num_rays=..., **kwargs) -> RayCaster`; the factory imports it lazily and reports `OptionalDependencyError` when the package or entry point is missing. Unknown caster names raise `ValueError`.
