# ADR: UniSim × UniRaster × UniRay Perception Co-Design

[English](adr-perception-codesign.md) | [中文](../zh/adr-perception-codesign.md)

## Status

Accepted for the 2.x perception contracts (#632). Amends the ray geometry decisions of [#472](adr-ray-perception-queries.md) and the plugin boundary of the batch render contract; narrows the terrain follow-up of #474 and the consumer work of #614. The impact assessments of the two plugin repositories link back to this page.

## Context

UniSim owns two plugin contracts, `RayCaster` and `BatchRenderer`, and the descriptors they consume. UniRay and UniRaster each implemented half of the producer side themselves, and the three repositories had drifted:

- A ray caster and a renderer each took body poses their own way. UniRaster read engine tensors directly, UniRay bound a pose layout per backend, and a host-bridge backend exposed poses only through a packet that also carried state and sensors.
- A backend advertised its perception projections by raising `NotImplementedError`. A consumer could not ask what a backend served before constructing anything.
- UniRay carried a second copy of every scene builder. Its Motrix builder read the compiled `motrixsim.SceneModel` while the UniSim projection re-parsed the source MJCF, so the same scene produced two different collision worlds.
- Static bodies such as a world or a table were absent from the pose plane, because only tracked bodies could be published.
- UniRaster's documented MuJoCo path read `mjModel` and `mjData` through a demo bridge instead of the public projections, and its manifest status was still `planned`.
- Fixed cameras ignored `env_origins` in both the reference renderer and UniRaster.
- Nothing versioned the contract between UniSim and its plugins.

Probing the Motrix runtime settled the geometry question: a MuJoCo plane keeps its source size but collides as the infinite plane, heightfield elevations are renormalized and their rows are flipped, a heightfield is raycast as its double-sided top surface without the skirt and base `mj_ray` intersects, and fragments and generated terrain exist only in the compiled model. A source re-parse describes a different world.

## Decision

**One owner for conversion.** UniSim converts engine state into the public descriptors. Plugins stay engine-agnostic: they consume a detached scene on the cold path and a caller-owned pose view on the hot path, and never a native model.

**The minimal public surface.** A backend that serves perception implements four cold-path projections and one binding on `SimBackend`: `get_ray_collision_description()`, `get_render_scene_description()`, `get_render_cameras()`, `get_ray_site_frames()` where it has sites, and `bind_body_pose()`. Provider roles are typing protocols in `unisim.perception.providers` (`BodyPoseProvider`, `RenderSceneProvider`, `RayCollisionProvider`, `TrackedBodyStateProvider`), not a second method set: a backend keeps one implementation surface and a consumer may type against the role it needs.

**One data plane for render and ray.** `bind_body_pose()` binds a `BodyPoseSource` once and every `pose_view()` returns a stable float32 `PoseTensorView` of `(num_envs, num_bodies, 3)` positions and unit `wxyz` quaternions that is authoritative for the latest completed step or reset. Selection, order, and missing bodies are resolved at bind time. The body axis includes the bodies physics cannot move as constant rows: the world is the identity and a static body keeps its authored pose, so a pose plane can carry every body of a scene. `PoseTensorView.select()` returns a zero-copy contiguous run and refuses to gather. Every source declares how it publishes through `PoseTransfer` and counts what it does in `transfer_stats`:

| Transfer | Execution | One read | Declared counters |
| --- | --- | --- | --- |
| `ALIASED` | `DEVICE_RESIDENT` (MJWarp), or a host-only backend | aliases backend-owned storage; no transfer | `h2d_*`, `d2h_*`, `synchronization_count` stay zero |
| `PACKED_PACKET` | `HOST_BRIDGE` (MuJoCo, Motrix) | one public packed read of the pose block, or none when the source shares a caller's packet | the plan's `h2d_count`, `h2d_bytes`, `d2h_count`, `synchronization_count` |

A read never hides a host transfer, a per-body transfer, or a synchronization. A backend that cannot pose a requested body fails closed with the fix instead of publishing a stale pose.

**One authority for geometry, identity, and runtime pose.** The backend that runs physics projects the scene. Motrix now reads its compiled `SceneModel` through `unisim.backend.motrix.ray_scene`, which presents it to the same MuJoCo-family projection MuJoCo and MJWarp use, so the three engines share one ray and render implementation. UniRay's native builders delegate to these projections and their private copies are removed (#632 follows up in the UniRay repository). Unsupported geometry fails closed in the projection and is declared before any call: Motrix projects planes, primitives, and heightfields, and rejects meshes, SDF geoms, and per-row variant geometry.

**Negotiation before construction.** `SimBackend.get_perception_capabilities()` returns `perception.*` declarations derived from the methods the backend class implements and the instance limits it records, so a declaration cannot drift from the surface it describes. The declarations ride on `get_capabilities()` and on the SDK-free inventory. `require_perception_support()` fails closed naming every missing feature with its reason. The public matrix:

| Feature | fake | mujoco | mjwarp | motrix |
| --- | --- | --- | --- | --- |
| `ray_collision` | contract scene | exact | exact | exact, compiled model |
| `ray_collision.mesh` | none in scene | exact | exact | unsupported |
| `ray_collision.heightfield` | none in scene | exact | exact | exact |
| `ray_scene` | contract scene | exact | exact | primitives; fails closed with a heightfield |
| `ray_geometry_state`, `ray_site_frames` | frames only | exact | exact | unsupported |
| `render_scene`, `render_cameras` | contract scene | exact | exact | unsupported |
| `body_pose` | host | `PACKED_PACKET` | `ALIASED` | `PACKED_PACKET` |

**A frozen reference consumer.** `PerceptionStack` binds a ray caster and a batch renderer to one backend over one pose plane. It negotiates, projects, hands each descriptor to the factory that builds its plugin, binds the pose plane on the shared body axis (render movers first, so the render layout is a zero-copy prefix and the ray scene is projected on the same axis), and after every physics boundary publishes one view to both. It contains no engine branch and touches no native model. The canonical scene of `unisim.perception.contract_scene` is served analytically by `FakeBackend(perception=True)` and as MJCF by every MuJoCo-family engine; its frozen vectors cover body order, the quaternion convention, static and dynamic rows, selected rows, reset, rebuild, device, and close. `assert_body_pose_provider_conformance()` and `assert_perception_stack_conformance()` are the shared test core; UniRay and UniRaster run the same functions against their plugins.

**Registration, version, and diagnostics.** `uniraster` becomes `available`. `PERCEPTION_CONTRACT_VERSION` versions the plugin contract; a plugin package declares the version it was built against as `UNISIM_PERCEPTION_CONTRACT_VERSION`, the factory refuses another version, and a package that declares none is accepted with a `DeprecationWarning` until UniSim 3.0. `describe_plugin()` reports status, installed version, and the error a creation would raise without importing the package. `RayCaster.rebuild()` joins the contract with its `supports_rebuild` flag, matching the renderer.

**Relationship to #614 and #474.** #614 owns the UniLab read-plan and observation consumer; this decision stops at the plugin boundary and leaves UniLab out of the contract. #474 asked for a public terrain projection; reading the compiled Motrix model serves generated terrain and source heightfields on Motrix, and the remaining terrain work stays with #474.

## Consequences

A consumer writes one code path for every engine and learns what a backend serves before it binds anything. Render and ray can no longer disagree about where a body is, because they read one view. Host-bridge and device-resident transfers stay distinct and are counted, so a collector shares one packed packet between state, sensors, and the pose plane.

The pose plane is wider than the tracked-body namespace: an unknown body raises `KeyError` with the scene wording the ray and render projections already used, and a posed body the backend does not track fails closed instead of publishing zeros.

Motrix gains a ray chain over generated terrain and heightfields and loses nothing: what it rejected before for lacking a faithful projection it now reads from the model it simulates. Its meshes still fail closed, and fixed variants and per-row mesh variants remain rejected at the capability layer.

The canonical scene and its vectors are now part of the contract. A change to a descriptor, a pose source, or a projection that moves a frozen answer is a contract change and bumps `PERCEPTION_CONTRACT_VERSION`.

UniSim still has no Motrix render projection, no mesh vertex streaming, and no per-environment scenes; these stay follow-ups of #632.

## Related decisions

- [Perception-ready ray geometry ADR](adr-ray-perception-queries.md) defines the collision companion this decision keeps as the one ray scene authority.
- [Batch render contract ADR](adr-batch-render.md) defines the visual scene and camera specs; this decision promotes `uniraster` to `available` and corrects fixed cameras to honor `env_origins`.
- [Capabilities ADR](adr-capabilities.md) defines the declaration types the `perception.*` features reuse.
