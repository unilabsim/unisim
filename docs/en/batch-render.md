# Batch-Render Plugin Contract

[English](batch-render.md) | [中文](../zh/batch-render.md)

UniSim defines a backend-neutral batch camera-render contract so a renderer implementation can produce multi-environment, multi-camera RGB-D frames from public scene and pose data without exposing engine-private types. One renderer owns a fixed output shape and renders one canonical visual scene for every environment. This revision delivers the contract, the MuJoCo-family scene projection, and a NumPy reference renderer; no GPU renderer plugin is released or validated yet, and only a single canonical scene without per-environment variants or visual domain randomization is supported.

## Public surface

All names are exported lazily-safe from the `unisim` package root, and the MuJoCo-family backends expose the projection through `SimBackend`:

- `BatchRenderer` — the abstract plugin lifecycle: `materialize(scene)` → pose updates → `bind_cameras(cameras)` → `render()` / `render_tensor()` → `rebuild(scene)` → `close()`.
- `RenderSceneDescription` — the detached visual scene consumed on the cold path.
- `GeomType` / `geom_type(...)` — the geometry kinds (`plane`, `sphere`, `box`, `cylinder`, `capsule`, `ellipsoid`, `mesh`) and the fail-closed mapping from a kind name or a MuJoCo geom code, shared with the ray-query contract.
- `MeshDescription` / `PoseTensorView` / `SiteFrameDescription` — the mesh asset, the caller-owned Torch pose view, and the site frame, shared with the ray-query contract.
- `CameraSpec` / `CameraAxes` / `camera_axes_vectors(...)` — one pinhole camera, its axis convention, and the unit axes of each convention.
- `RendererCapabilities` — the fine-grained capability declaration.
- `RenderOutputSpec` / `RenderResult` / `RenderTensorResult` — the fixed output format and the host and Torch result containers.
- `require_render_scene_support(...)` / `require_camera_support(...)` — the fail-closed negotiation helpers.
- `BATCH_RENDERER_SPECS` / `batch_renderer_spec(...)` — the declared plugin manifest, a tuple of `PluginSpec` records.
- `create_batch_renderer(...)` — the lazy factory dispatch.
- `FakeBatchRenderer` — the NumPy analytic reference renderer.
- `assert_batch_renderer_conformance(...)` — the reusable conformance check for plugin authors.
- `SimBackend.get_render_scene_description(...)` / `SimBackend.get_render_cameras(...)` — the backend cold-path projections.

## Type boundary

The host profile is NumPy-only: scenes, cameras, poses, environment origins, and `render()` results are NumPy arrays. The tensor profile accepts and returns Torch tensors through `update_pose_tensor()` and `render_tensor()` without changing package import behavior. Engine-native models and data, Warp arrays, CUDA pointers, streams, events, light-field capsules, and every other renderer-private type must never appear in signatures or results. Importing `unisim` never imports an engine SDK or Torch; the contract lives in `unisim.perception.batch_render`, the reference renderer in `unisim.perception.fake_render`, and the MuJoCo-family projection in `unisim.backend.render_scene`. The descriptors and table validation shared with the ray-query contract live in `unisim.perception.descriptors`, the tensor-profile rules and the Torch device-label grammar in `unisim.utils.tensor_profile`, and the plugin manifest record and dispatch in `unisim.manifest` and `unisim.factory`; none of them imports an engine SDK or Torch either. Plugin packages are imported lazily by `create_batch_renderer()`, tensor methods import Torch lazily, and a missing package or entry point fails closed. A renderer may implement only the device-resident tensor profile; NumPy pose writes and host readback are independent optional capabilities.

## Scene description

`RenderSceneDescription` is a validated, detached, write-protected structure of arrays with one record per geom: `geom_types`, `geom_sizes` `(G, 3)`, `geom_local_pos` `(G, 3)`, `geom_local_quat` `(G, 4)` unit `wxyz`, `geom_body_ids` `(G,)`, and `geom_colors` `(G, 4)`, plus the dynamic-body axis `body_names`. Sizes follow the MuJoCo-style primitive conventions of the ray-query scene. A geom whose `geom_body_ids` is `-1` is static: its pose is already expressed in the environment-local frame and a renderer bakes it into its background. Every other geom belongs to the dynamic body it names, is expressed in that body's frame, and a renderer groups such geoms per body into a dynamic registry that it poses from the public pose source. `geom_names` default to `geom_<i>`, `geom_tags` are opaque source-qualified labels, `body_parent_ids` is the optional acyclic dynamic-body ancestry, and `approximations` lists the opaque labels of cold-path conversions that are not faithful to the native renderer.

`geom_colors` are resolved display-referred sRGB RGBA values in `[0, 1]`; an alpha below one is transparency that the renderer must declare. A plane is the infinite `z = 0` plane of its geom frame with normal `+z` and ignores its sizes. A mesh geom references one deduplicated `MeshDescription` asset through `geom_mesh_ids`; its float32 points and flat triangle indices are in the geom frame and zero-area triangles are rejected. The mesh asset is one of the descriptors both perception contracts share, so a consumer binds one mesh representation for the ray and the render path, and both scene descriptions validate their tables with the same rules. `geom_types` may be built from kind names, `GeomType` members, or MuJoCo geom codes and is always stored as `GeomType` members; `axes` and `camera_axes` are always stored as `CameraAxes` members.

## Cameras

`CameraSpec` describes one perspective pinhole camera independently of any scene: `width` and `height` in pixels, the vertical field of view `fov_y` in degrees, square pixels with the principal point at the image center, and pixels sampled at their centers row-major from the top-left. `offset_pos` and `offset_quat` place the camera frame in its mount frame. The only camera convention is `opengl`: the camera looks along `-Z` with `+Y` up and `+X` right, matching MuJoCo and Vulkan. `mount_body=None` is a camera fixed in the environment-local frame; any other value makes the camera follow the world pose of that dynamic body, optionally through the site frame `mount_site`. `far` is the clipping distance in metres and may not exceed the finite range of the `float16` depth channel; a pixel with no surface within `far` reports exactly `far`. `hidden_body_names` hides every geom owned by a listed body or by a body descending from it, and `hidden_geom_names` hides geoms by name; both form the camera's self-occlusion filter.

## Lifecycle

The output shape `(num_envs, num_cameras, height, width, 4)` is fixed at construction and every later call validates against it.

1. `materialize(scene)` binds the visual scene on the cold path. A scene with a feature the renderer does not declare fails closed, materializing twice fails, and every dynamic body pose is the identity until a pose update writes it.
2. `bind_pose_layout(body_names)` fixes the dynamic-body identity axis of the tensor profile. The names must equal the scene's `body_names`, and the layout binds once.
3. `bind_cameras(cameras)` binds exactly `num_cameras` cameras that share the renderer's resolution, use a declared axis convention, and name only bodies of the materialized scene. Mount and filter names resolve here, once; a render never resolves a name. Binding again replaces the previous camera set.
4. `update_pose_tensor(pose)` aliases one caller-owned `PoseTensorView` for the whole batch. Renderers that also declare NumPy pose sync accept world-space `(rows, num_bodies, 3)` and `(rows, num_bodies, 4)` arrays through `update_pose(body_pos, body_quat, env_ids=None)`.
5. `render_tensor(env_origins=None, env_ids=None)` returns persistent device views. Renderers that also declare host readback return detached host results through `render(env_ids=None, env_origins=None)`. `env_origins` is a `(num_envs, 3)` array of environment-frame origins in world space, with `None` meaning zero origins, and `env_ids` selects a validated subset of rows whose order the result rows follow.
6. `rebuild(scene)` replaces the scene on the cold path. Topology, sizes, and mesh assets change only here, and the replacement invalidates the pose layout, the bound cameras, and every previously returned view.
7. `close()` releases the renderer, is idempotent, and makes every later call fail.

```python
renderer = create_batch_renderer("fake", num_envs=64, num_cameras=2, width=128, height=128)
renderer.materialize(scene)                  # cold path: validate and build
renderer.bind_pose_layout(scene.body_names)  # cold path: fix the dynamic-body axis
renderer.bind_cameras(cameras)               # cold path: resolve mounts and filters once
renderer.update_pose(body_pos, body_quat)    # hot path: validated arrays
result = renderer.render()                   # hot path: fixed shape, no unbounded allocation
renderer.close()
```

## Output and pose ownership

Channels are R, G, B in `[0, 1]` followed by z-depth in metres measured along the optical axis. The host profile returns a `RenderResult` whose float32 `rgbd` array is detached from the renderer, so a later call does not overwrite it. The tensor profile returns a `RenderTensorResult` whose `rgbd` is a `float16` view into renderer-owned persistent buffers: the next `render_tensor()` with the same row count reuses it, a different row count gets its own buffer, and a consumer that keeps a result across calls copies it into storage it owns. RGB values in the tensor profile therefore carry `float16` precision.

`update_pose_tensor()` aliases the caller's storage instead of copying it. The view must match the bound layout exactly, hold float32 tensors shaped `(num_envs, num_bodies, 3)` and `(num_envs, num_bodies, 4)` with unit `wxyz` quaternions on an accepted device, and have positive non-overlapping strides with innermost stride one, so a packed host-bridge packet is accepted as is. A renderer must not materialize `.contiguous()`, create a render-specific pose transfer, or synchronize the caller's stream. `render_tensor()` launches on the caller's current stream and performs no host readback or implicit synchronization.

## Capabilities and fail-closed negotiation

`get_render_capabilities()` returns an immutable `RendererCapabilities`. An undeclared capability fails closed with `UnsupportedCapabilityError` at the call that needs it, never by dropping geometry or silently degrading.

| Field | Declares |
| --- | --- |
| `supports_host_readback` / `supports_pose_sync` | the NumPy result path of `render()` and the NumPy pose writes of `update_pose()` |
| `supports_dynamic_bodies` / `supports_primitives` / `supports_meshes` / `supports_plane` / `supports_transparency` | which scene features render; a scene with an undeclared feature fails at `materialize()` |
| `supports_camera_filter` / `supports_rebuild` | per-camera self-occlusion filters and the cold `rebuild()` replacement |
| `supports_tensor_pose_sync` / `supports_tensor_render` / `supports_device_output` | the Torch-native profile of `update_pose_tensor()` and `render_tensor()` |
| `torch_devices` / `stream_event_ownership` | the exact accepted Torch devices and the ordering policy, which is `caller` only |
| `supports_cuda_graph` | that both tensor operations can be captured and replayed |
| `camera_axes` / `camera_chunking` / `min_depth` | the OpenGL convention, whether cameras render in `none`, `fixed`, or `adaptive` chunks, and the smallest reportable z-depth |
| `supports_variants` / `supports_dynamic_geometry` | reserved; both must stay `False` because this revision has no per-environment scene axis and no runtime geometry transport |

## MuJoCo-family projection

`SimBackend.get_render_scene_description(visual_groups=(0, 1, 2), textures="reject")` and `SimBackend.get_render_cameras(camera_names, width=..., height=..., far=...)` project the canonical visual scene on the cold path. The MuJoCo backend reads its playback model, the visual twin whose bodies and ancestry match the physics model, and the MJWarp backend compiles the validated playback file the same way. Both fail closed when one scene cannot describe every environment: per-environment fixed variants and generated terrain are rejected.

Both backends run the same `RenderProjection` implementation and supply only the four facts that differ between them: the visual model, the physics model, the current physics `geom_size` table, and whether environments differ. The projection and the ray-collision projection read a model through the same readers in `unisim.backend.mujoco_projection` — body aliases, geom tables, geom names and tags, mesh assets, and heightfield triangulation — so the two descriptors of one model never disagree about an asset.

A geom is enabled when its group is in `visual_groups`, MuJoCo's default visibility being groups 0 to 2, and its resolved alpha is positive, so collision-only geoms never leave a ghost in the render. Geoms of static bodies are baked into the environment-local frame, geoms of a jointed or mocap body attach to that body, and geoms of a body welded to one fold into it, so the dynamic axis contains only bodies physics can pose. Every posed body must exist under the same name in the physics model, be jointed or mocap there too, and sit at the same offset from its posed parent; a posed body that physics cannot drive fails the projection instead of producing geometry that would never move.

| Source feature | This revision |
| --- | --- |
| Sphere, box, capsule, cylinder, ellipsoid | analytic primitive with its compiled size |
| Plane | infinite plane; MuJoCo's own renderer draws a finite quad |
| Mesh | the compiled mesh through the shared `geom_mesh` extraction, in the geom frame, with zero-area triangles dropped |
| Heightfield | the top surface triangulated into the mesh asset `mujoco:hfield:<name>` |
| Color | the geom's own rgba, or its material's rgba when the geom keeps the default gray |
| Texture | rejected; `textures="base_color"` flattens it to the resolved color and records `mujoco:texture:base_color` in `approximations` |
| Transparency | carried as alpha and rendered only by a renderer that declares `supports_transparency` |
| Fixed camera | projected as `opengl` axes with MuJoCo's vertical field of view; a camera on a static body becomes environment-fixed |
| Tracking camera | rejected, because its viewpoint is not a function of the mount alone |
| Geom group | recorded per geom as the tag `mujoco:geom_group:<n>` |

The projection is a static snapshot of the playback model, so visual domain randomization is unsupported. Among the reset terms only `geom_size` changes rendered geometry, and only for a primitive that is both rendered and simulated. Once a scene is projected, the backend pins the authored sizes of those geoms: a size that reset randomization already changed fails the projection, a later `geom_size` write that would resize one of them fails closed, and a write that leaves them at their authored size passes, so collision-only geoms stay randomizable. Such a geom needs a name, because its physics counterpart is found by name.

## Reference implementation and conformance

`FakeBatchRenderer` is a NumPy analytic renderer built on `FakeRayCaster`; both fakes take their body poses and their CPU tensor input validation from `unisim.perception.fake_tensor`, so they accept the same tensor profile and report the same diagnostics. It declares host readback, pose sync, dynamic bodies, primitives, meshes, planes, camera filters, rebuild, the complete tensor profile on the CPU, the OpenGL camera convention, and fixed camera chunking. Its depth is exact for the analytic surfaces of the contract; its RGB is a headlight Lambert shade of `geom_colors` and not a physical match of any engine renderer, so conformance compares depth and surface identity and never RGB values. `assert_batch_renderer_conformance(renderer, depth_atol=0.02)` runs a canonical scene, one infinite ground plane under a wide thin slab owned by a single dynamic body and viewed by a camera two metres above it, through the lifecycle: feature negotiation, camera binding, row selection, environment origins, clipping at `far`, pose sync, camera filters, the tensor profile when Torch is available, rebuild, and close. It mutates and closes the renderer, so it runs on a dedicated instance; `depth_atol` relaxes the depth checks for a renderer whose background is an approximation.

## Plugin discovery

`BATCH_RENDERER_SPECS` declares `uniraster` with the package name `uniraster` and the status `planned`: the package is not released, and `create_batch_renderer("uniraster")` fails closed with `BackendError` before any import. A plugin exposes `create_batch_renderer(num_envs=..., num_cameras=..., width=..., height=..., **kwargs) -> BatchRenderer`. The factory validates the four shape integers before it imports anything, imports an available plugin lazily, raises `OptionalDependencyError` when the package or the entry point is missing, and raises `BackendError` when the plugin returns something that is not a `BatchRenderer` or whose shape differs from the request. `"fake"` selects the in-package reference renderer. The manifest records are `PluginSpec` and the dispatch is the one `create_ray_caster()` runs on; only the declared family differs. The status becomes `available` in the UniSim change that accepts the plugin.

## Scope of this revision

This revision covers the contract, the MuJoCo-family projection, and the reference renderer. Per-environment scenes and variants, runtime geometry transport, visual domain randomization, textured and physically based materials, and deformation are out of scope and fail closed or stay reserved. The UniRaster plugin, asset decimation, and the UniLab read-plan and observation consumer are separate work packages tracked by #614.
